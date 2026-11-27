"""Persistencia PostgreSQL exclusiva do NLI."""

from __future__ import annotations

from typing import Any

import psycopg2
from psycopg2.extras import Json, execute_batch

from config import settings


def connect():
    return psycopg2.connect(settings.database_url)


def validate_source(conn) -> dict[str, Any]:
    with conn.cursor() as cursor:
        cursor.execute("SELECT to_regclass(%s)", (f"public.{settings.source_table}",))
        if cursor.fetchone()[0] is None:
            raise RuntimeError(f"Tabela de origem ausente: public.{settings.source_table}")
        cursor.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_schema='public' AND table_name=%s",
            (settings.source_table,),
        )
        columns = {row[0] for row in cursor.fetchall()}
        # A origem padrao e `analise_bert_full` (status + is_hate), mas o
        # recorte eleitoral usa a saida BERT, cuja elegibilidade e dada por
        # `status + binary_label`. Os campos obrigatorios universais sao a
        # chave e o texto; a expressao `source_filter` e executada abaixo e
        # valida as demais colunas no proprio PostgreSQL.
        required = {settings.source_id_column, settings.text_column}
        missing = sorted(required - columns)
        if missing:
            raise RuntimeError(f"Colunas ausentes em {settings.source_table}: {missing}")
        cursor.execute(f"SELECT count(*) FROM public.{settings.source_table} WHERE {settings.source_filter}")
        eligible = cursor.fetchone()[0]
    return {"source_table": settings.source_table, "required_columns": sorted(required), "eligible_records": eligible}


def ensure_schema(conn) -> None:
    with conn.cursor() as cursor:
        cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS public.{settings.output_table} (
                source_id BIGINT PRIMARY KEY,
                text_sha256 TEXT NOT NULL,
                layer3_label TEXT,
                layer3_confidence DOUBLE PRECISION,
                layer3_probabilities JSONB,
                layer3_decision TEXT,
                layer3_protocol TEXT,
                layer3_status TEXT,
                layer3_error TEXT,
                layer3_inferred_at TIMESTAMPTZ,
                layer4_labels TEXT[],
                layer4_details JSONB,
                layer4_decision TEXT,
                layer4_hypothesis_set TEXT,
                layer4_model_revision TEXT,
                layer4_status TEXT,
                layer4_error TEXT,
                layer4_inferred_at TIMESTAMPTZ,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                CHECK (layer3_label IS NULL OR layer3_label IN ('N1','N2','N3','N4','N5','ABSTAIN')),
                CHECK (layer3_status IS NULL OR layer3_status IN ('ok','empty','error')),
                CHECK (layer4_status IS NULL OR layer4_status IN ('ok','empty','error'))
            )
        """)
        cursor.execute(f"CREATE INDEX IF NOT EXISTS {settings.output_table}_c3_status_idx ON public.{settings.output_table}(layer3_status)")
        cursor.execute(f"CREATE INDEX IF NOT EXISTS {settings.output_table}_c4_status_idx ON public.{settings.output_table}(layer4_status)")
    conn.commit()


def fetch_pending(conn, layer: int, after_id: int, limit: int) -> list[tuple[int, str]]:
    status = f"layer{layer}_status"
    retry_clause = f"(o.{status} IS NULL OR o.{status} = 'error')" if settings.retry_errors else f"o.{status} IS NULL"
    c3_ready = "AND o.layer3_status = 'ok'" if layer == 4 else ""
    sql = f"""
        SELECT s.{settings.source_id_column}, s.{settings.text_column}
        FROM public.{settings.source_table} s
        LEFT JOIN public.{settings.output_table} o ON o.source_id = s.{settings.source_id_column}
        WHERE s.{settings.source_id_column} > %s
          AND ({settings.source_filter})
          AND {retry_clause}
          {c3_ready}
        ORDER BY s.{settings.source_id_column}
        LIMIT %s
    """
    with conn.cursor() as cursor:
        cursor.execute(sql, (after_id, limit))
        return [(int(row[0]), row[1] or "") for row in cursor.fetchall()]


def pending_count(conn, layer: int) -> int:
    """Conta o trabalho pendente da camada para a barra de progresso e ETA."""
    status = f"layer{layer}_status"
    retry_clause = f"(o.{status} IS NULL OR o.{status} = 'error')" if settings.retry_errors else f"o.{status} IS NULL"
    c3_ready = "AND o.layer3_status = 'ok'" if layer == 4 else ""
    sql = f"""
        SELECT count(*)
        FROM public.{settings.source_table} s
        LEFT JOIN public.{settings.output_table} o ON o.source_id = s.{settings.source_id_column}
        WHERE ({settings.source_filter})
          AND {retry_clause}
          {c3_ready}
    """
    with conn.cursor() as cursor:
        cursor.execute(sql)
        return int(cursor.fetchone()[0])


def save_c3(conn, rows: list[dict[str, Any]]) -> None:
    sql = f"""
        INSERT INTO public.{settings.output_table} (
            source_id, text_sha256, layer3_label, layer3_confidence, layer3_probabilities,
            layer3_decision, layer3_protocol, layer3_status, layer3_error, layer3_inferred_at, updated_at
        ) VALUES (%(source_id)s, %(text_sha256)s, %(label)s, %(confidence)s, %(probabilities)s,
                  %(decision)s, %(protocol)s, %(status)s, %(error)s, now(), now())
        ON CONFLICT (source_id) DO UPDATE SET
            text_sha256=EXCLUDED.text_sha256, layer3_label=EXCLUDED.layer3_label,
            layer3_confidence=EXCLUDED.layer3_confidence, layer3_probabilities=EXCLUDED.layer3_probabilities,
            layer3_decision=EXCLUDED.layer3_decision, layer3_protocol=EXCLUDED.layer3_protocol,
            layer3_status=EXCLUDED.layer3_status, layer3_error=EXCLUDED.layer3_error,
            layer3_inferred_at=now(), updated_at=now()
    """
    payload = [dict(row, probabilities=Json(row.get("probabilities"))) for row in rows]
    with conn.cursor() as cursor:
        execute_batch(cursor, sql, payload, page_size=100)
    conn.commit()


def save_c4(conn, rows: list[dict[str, Any]]) -> None:
    sql = f"""
        UPDATE public.{settings.output_table} SET
            text_sha256=%(text_sha256)s, layer4_labels=%(labels)s, layer4_details=%(details)s,
            layer4_decision=%(decision)s, layer4_hypothesis_set=%(hypothesis_set)s,
            layer4_model_revision=%(model_revision)s, layer4_status=%(status)s,
            layer4_error=%(error)s, layer4_inferred_at=now(), updated_at=now()
        WHERE source_id=%(source_id)s
    """
    payload = [dict(row, details=Json(row.get("details"))) for row in rows]
    with conn.cursor() as cursor:
        execute_batch(cursor, sql, payload, page_size=100)
    conn.commit()


def progress(conn) -> dict[str, Any]:
    with conn.cursor() as cursor:
        cursor.execute(f"SELECT count(*) FROM public.{settings.source_table} WHERE {settings.source_filter}")
        eligible = cursor.fetchone()[0]
        cursor.execute(f"""
            SELECT count(*),
                   count(*) FILTER (WHERE layer3_status='ok'),
                   count(*) FILTER (WHERE layer3_status='error'),
                   count(*) FILTER (WHERE layer4_status='ok'),
                   count(*) FILTER (WHERE layer4_status='error')
            FROM public.{settings.output_table}
        """)
        total, c3_ok, c3_error, c4_ok, c4_error = cursor.fetchone()
    return {"eligible": eligible, "output_rows": total, "layer3_ok": c3_ok, "layer3_error": c3_error, "layer4_ok": c4_ok, "layer4_error": c4_error}
