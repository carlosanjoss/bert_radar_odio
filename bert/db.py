"""Inspeção de schema e camada de acesso ao PostgreSQL (psycopg2)."""
from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Dict, List, Optional, Tuple

import psycopg2
import psycopg2.extras
from psycopg2 import sql

from config import settings

log = logging.getLogger("radar.db")


@contextmanager
def get_connection():
    """Abre uma conexão com o banco. Autocommit desligado (commits explícitos)."""
    conn = psycopg2.connect(settings.database_url)
    try:
        yield conn
    finally:
        conn.close()


def introspect_source(conn) -> Tuple[str, List[Dict]]:
    """Lê o schema REAL da tabela de origem.

    Retorna (pk_column, columns) onde cada column é um dict com
    name / coltype / notnull / is_pk. Não assume nenhuma estrutura.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT a.attname,
                   pg_catalog.format_type(a.atttypid, a.atttypmod) AS coltype,
                   a.attnotnull,
                   COALESCE(pk.attnum IS NOT NULL, FALSE) AS is_pk
            FROM pg_attribute a
            JOIN pg_class c ON c.oid = a.attrelid
            JOIN pg_namespace n ON n.oid = c.relnamespace
            LEFT JOIN (
                SELECT i.indrelid, unnest(i.indkey) AS attnum
                FROM pg_index i
                WHERE i.indisprimary
            ) pk ON pk.indrelid = a.attrelid AND pk.attnum = a.attnum
            WHERE c.relname = %s
              AND n.nspname = 'public'
              AND a.attnum > 0
              AND NOT a.attisdropped
            ORDER BY a.attnum
            """,
            (settings.source_table,),
        )
        rows = cur.fetchall()

    if not rows:
        raise RuntimeError(
            f"Tabela de origem não encontrada: public.{settings.source_table}"
        )

    columns = [
        {"name": r[0], "coltype": r[1], "notnull": r[2], "is_pk": r[3]}
        for r in rows
    ]
    pk_col = next(
        (c["name"] for c in columns if c["is_pk"]),
        settings.id_column,
    )
    return pk_col, columns


def _bert_columns_ddl() -> List[str]:
    cats = settings.categories
    ddl = [
        "binary_label TEXT",
        "binary_score DOUBLE PRECISION",
        "hate_probability DOUBLE PRECISION",
        "binary_original_content_tokens INTEGER",
        "binary_truncated_policy_b BOOLEAN",
        "multilabel_labels TEXT[]",
    ]
    ddl += [f'score_{c} DOUBLE PRECISION' for c in cats]
    ddl += [
        "multilabel_original_content_tokens INTEGER",
        "multilabel_truncated_policy_b BOOLEAN",
        "binary_model_repo TEXT",
        "binary_model_revision TEXT",
        "multilabel_model_repo TEXT",
        "multilabel_model_revision TEXT",
        "inferred_at TIMESTAMPTZ NOT NULL DEFAULT now()",
        "processing_time_ms INTEGER",
        "status TEXT NOT NULL DEFAULT 'pending'",
        "error_message TEXT",
    ]
    return ddl


def ensure_schema(conn) -> Dict:
    """Inspeciona a origem e cria a tabela de destino se necessário.

    A tabela de destino espelha TODAS as colunas da origem (mesmos nomes e
    tipos), preservando identificadores e relacionamentos, e acrescenta as
    colunas de resultado da inferência BERT.
    """
    pk_col, columns = introspect_source(conn)
    out = settings.output_table

    mirror_cols = [c for c in columns if c["name"] != pk_col]

    col_defs: List[str] = [
        "bert_row_id BIGSERIAL PRIMARY KEY",
        f"original_id {next(c['coltype'] for c in columns if c['name'] == pk_col)} "
        f"NOT NULL UNIQUE REFERENCES public.{settings.source_table}({pk_col}) "
        f"ON DELETE CASCADE",
    ]
    for c in mirror_cols:
        col_defs.append(f'{c["name"]} {c["coltype"]}')

    col_defs += _bert_columns_ddl()

    ddl = (
        f'CREATE TABLE IF NOT EXISTS public.{out} (\n  '
        + ",\n  ".join(col_defs)
        + "\n);"
    )

    with conn.cursor() as cur:
        cur.execute(ddl)
        # Índices de consulta (idempotentes).
        cur.execute(
            f'CREATE INDEX IF NOT EXISTS idx_{out}_binary_label '
            f'ON public.{out} (binary_label);'
        )
        cur.execute(
            f'CREATE INDEX IF NOT EXISTS idx_{out}_status '
            f'ON public.{out} (status);'
        )
        cur.execute(
            f'CREATE INDEX IF NOT EXISTS idx_{out}_multilabel_labels '
            f'ON public.{out} USING gin (multilabel_labels);'
        )
    conn.commit()

    log.info(
        "Schema pronto: public.%s (espelha %d colunas de public.%s; pk origem=%s)",
        out,
        len(mirror_cols),
        settings.source_table,
        pk_col,
    )
    return {"pk_col": pk_col, "mirror_cols": mirror_cols, "columns": columns}


def _scope_clauses(pk_col: str) -> Tuple[str, str, str, str]:
    """Cláusulas de escopo: (join, where_extra, key_expr, select_prefix).

    - balanced : INNER JOIN na seleção; keyset por w.seq (round-robin).
    - rest     : ANTI-JOIN na seleção (complemento); keyset por s.id.
    - all      : sem filtro; keyset por s.id.
    """
    wl = settings.worklist_table
    scope = settings.effective_scope

    if scope == "balanced":
        join = f" JOIN public.{wl} w ON w.original_id = s.{pk_col}"
        return join, "", "w.seq", "w.seq, "

    if scope == "rest":
        where = (
            f" AND NOT EXISTS (SELECT 1 FROM public.{wl} w0 "
            f"WHERE w0.original_id = s.{pk_col})"
        )
        return "", where, f"s.{pk_col}", ""

    return "", "", f"s.{pk_col}", ""


def worklist_exists(conn) -> bool:
    with conn.cursor() as cur:
        cur.execute("SELECT to_regclass(%s)", (f"public.{settings.worklist_table}",))
        return cur.fetchone()[0] is not None


def platform_counts(conn) -> Dict[str, int]:
    """Nº de registros analisáveis (texto não vazio) por rede social."""
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT {settings.platform_column}, count(*)
            FROM public.{settings.source_table}
            WHERE {settings.text_column} IS NOT NULL
              AND btrim({settings.text_column}) <> ''
            GROUP BY {settings.platform_column}
            ORDER BY count(*) DESC
            """
        )
        return {r[0]: r[1] for r in cur.fetchall()}


def balance_plan(conn) -> Dict:
    """Plano de balanceamento: contagem por rede, cota e total."""
    counts = platform_counts(conn)
    if not counts:
        return {"counts": {}, "min": 0, "quota": 0, "platforms": 0, "total": 0}
    mn = min(counts.values())
    quota = settings.balance_per_platform or mn
    return {
        "counts": counts,
        "min": mn,
        "quota": quota,
        "platforms": len(counts),
        "total": quota * len(counts),
    }


def ensure_worklist(conn, rebuild: bool = False) -> Dict:
    """Cria/popula a seleção balanceada por rede social.

    A seleção é determinística (ordenada por md5(semente || id)) e uniforme
    dentro de cada plataforma, de modo que execuções repetidas escolhem
    exatamente os mesmos registros.
    """
    plan = balance_plan(conn)
    quota = plan["quota"]
    wl = settings.worklist_table
    seed = settings.balance_seed
    expected = quota * plan["platforms"]

    with conn.cursor() as cur:
        # Reaproveita a seleção existente (é determinística) se já estiver
        # completa, para não recriar a cada execução.
        cur.execute("SELECT to_regclass(%s)", (f"public.{wl}",))
        exists = cur.fetchone()[0] is not None
        has_seq = False
        if exists:
            cur.execute(
                "SELECT count(*) FROM information_schema.columns "
                "WHERE table_schema='public' AND table_name=%s AND column_name='seq'",
                (wl,),
            )
            has_seq = cur.fetchone()[0] > 0
        if exists and has_seq and not rebuild:
            cur.execute(f"SELECT count(*) FROM public.{wl}")
            n = cur.fetchone()[0]
            if n == expected:
                plan["selected"] = n
                log.info("Reaproveitando seleção balanceada existente (%d registros).", n)
                return plan

        cur.execute(f"DROP TABLE IF EXISTS public.{wl}")
        cur.execute(
            f"""
            CREATE TABLE public.{wl} (
                seq BIGINT PRIMARY KEY,
                original_id BIGINT NOT NULL UNIQUE
            )
            """
        )
        # Ordem round-robin: (rn-1)*P + rank_da_rede.
        #   rn     = posição do registro dentro da própria rede (amostragem
        #            determinística por md5(semente||id))
        #   prank  = índice estável da rede (ordem alfabética)
        # Assim o processamento pega a 1ª amostra de cada rede, depois a 2ª de
        # cada, ... de modo que QUALQUER prefixo da execução já está balanceado.
        cur.execute(
            f"""
            WITH ranked AS (
                SELECT {settings.id_column} AS id,
                       {settings.platform_column} AS plat,
                       row_number() OVER (
                           PARTITION BY {settings.platform_column}
                           ORDER BY md5(%s || {settings.id_column}::text)
                       ) AS rn
                FROM public.{settings.source_table}
                WHERE {settings.text_column} IS NOT NULL
                  AND btrim({settings.text_column}) <> ''
            ),
            plats AS (
                SELECT plat, row_number() OVER (ORDER BY plat) - 1 AS prank
                FROM (SELECT DISTINCT plat FROM ranked) d
            )
            INSERT INTO public.{wl} (seq, original_id)
            SELECT (r.rn - 1) * (SELECT count(*) FROM plats) + p.prank,
                   r.id
            FROM ranked r
            JOIN plats p ON p.plat = r.plat
            WHERE r.rn <= %s
            """,
            (seed, quota),
        )
        log.info(
            "Seleção balanceada (round-robin) criada em public.%s: %d registros "
            "(%d por rede x %d redes).",
            wl,
            quota * plan["platforms"],
            quota,
            plan["platforms"],
        )
        cur.execute(f"SELECT count(*) FROM public.{wl}")
        plan["selected"] = cur.fetchone()[0]
    conn.commit()
    return plan


def count_remaining(conn, pk_col: str, retry_errors: bool) -> int:
    """Quantos registros (da seleção) ainda não têm resultado gravado.

    - retry_errors=False: pula qualquer registro já gravado (ok/empty/error).
    - retry_errors=True:  só pula os 'ok'; reprocessa empty/error.
    """
    status_filter = " AND o.status = 'ok'" if retry_errors else ""
    join, where_extra, _key, _prefix = _scope_clauses(pk_col)
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT count(*)
            FROM public.{settings.source_table} s
            {join}
            WHERE NOT EXISTS (
                SELECT 1 FROM public.{settings.output_table} o
                WHERE o.original_id = s.{pk_col}{status_filter}
            )
            {where_extra}
            """
        )
        return cur.fetchone()[0]


def fetch_batch(
    conn,
    pk_col: str,
    last_id,
    limit: int,
    retry_errors: bool,
) -> List[Tuple]:
    """Busca o próximo lote.

    - Modo normal: keyset por id (`s.id > last_id`).
    - Modo balanceado: keyset por `w.seq` (ordem round-robin das redes), de
      modo que qualquer prefixo da execução fica equilibrado entre redes.
    """
    _, columns = introspect_source(conn)
    mirror_cols = [c["name"] for c in columns if c["name"] != pk_col]
    select_cols = [pk_col] + mirror_cols

    status_filter = " AND o.status = 'ok'" if retry_errors else ""

    col_list = ", ".join(f"s.{c}" for c in select_cols)
    join, where_extra, key_expr, prefix = _scope_clauses(pk_col)

    query = f"""
        SELECT {prefix}{col_list}
        FROM public.{settings.source_table} s
        {join}
        WHERE {key_expr} > %s
          AND NOT EXISTS (
              SELECT 1 FROM public.{settings.output_table} o
              WHERE o.original_id = s.{pk_col}{status_filter}
          )
          {where_extra}
        ORDER BY {key_expr}
        LIMIT %s
    """
    with conn.cursor() as cur:
        cur.execute(query, (last_id, limit))
        rows = cur.fetchall()
    names = (["__seq"] if prefix else []) + [pk_col] + mirror_cols
    return rows, names


def bert_derived_columns() -> List[str]:
    """Colunas derivadas (resultado) na ordem esperada pela DDL."""
    cats = settings.categories
    return (
        [
            "binary_label",
            "binary_score",
            "hate_probability",
            "binary_original_content_tokens",
            "binary_truncated_policy_b",
            "multilabel_labels",
        ]
        + [f"score_{c}" for c in cats]
        + [
            "multilabel_original_content_tokens",
            "multilabel_truncated_policy_b",
            "binary_model_repo",
            "binary_model_revision",
            "multilabel_model_repo",
            "multilabel_model_revision",
            "processing_time_ms",
            "status",
            "error_message",
        ]
    )


def prepare_insert(mirror_cols: List[str], on_conflict: str) -> Tuple[str, List[str]]:
    """Monta o INSERT compatível com execute_values.

    Retorna (sql_com_%s, all_cols).
    """
    all_cols = ["original_id"] + mirror_cols + bert_derived_columns()

    if on_conflict == "update":
        update_cols = bert_derived_columns()
        conflict_sql = "ON CONFLICT (original_id) DO UPDATE SET " + ", ".join(
            f"{c} = EXCLUDED.{c}" for c in update_cols
        )
    else:
        conflict_sql = "ON CONFLICT (original_id) DO NOTHING"

    sql = (
        f"INSERT INTO public.{settings.output_table} "
        f"({', '.join(all_cols)}) VALUES %s {conflict_sql}"
    )
    return sql, all_cols
