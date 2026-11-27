"""Classifica um periodo ja normalizado para o dashboard do Radar Odio.

O destino e o mesmo contrato consumido pelo dashboard:
  analise_bert_fonte.text_normalized -> periodo_eleicoes_1_turno -> periodo_eleicoes_1_turno_bert

Por seguranca, a execucao padrao e somente leitura. Use --apply para gravar.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import psycopg2.extras
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import db
import pipeline
from config import settings
from models import EnsembleClassifier, resolve_device

log = logging.getLogger("radar.periodo_dashboard")

SOURCE_TABLE = "periodo_eleicoes_1_turno"
OUTPUT_TABLE = "periodo_eleicoes_1_turno_bert"
NORMALIZED_SOURCE_TABLE = "analise_bert_fonte"

RAW_COLUMNS = (
    "kind", "source_id", "platform", "content_type", "external_id",
    "post_external_id", "parent_external_id", "author", "title", "url",
    "language", "is_anchor", "published_at", "collected_at", "text_raw",
    "text_normalized", "normalized_at",
)


def parse_day(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def period_bounds(start: date, end: date) -> tuple[datetime, datetime]:
    if end < start:
        raise ValueError("--ate deve ser igual ou posterior a --desde")
    return (
        datetime.combine(start, datetime.min.time(), tzinfo=timezone.utc),
        datetime.combine(end + timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc),
    )


def configure_pipeline() -> None:
    settings.source_table = SOURCE_TABLE
    settings.output_table = OUTPUT_TABLE
    settings.scope = "all"
    settings.balance_by_platform = False


def source_columns(conn, table: str) -> set[str]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT column_name FROM information_schema.columns
            WHERE table_schema='public' AND table_name=%s
            """,
            (table,),
        )
        return {row[0] for row in cur.fetchall()}


def validate_contract(conn) -> None:
    required = {"id", "published_at", "text_normalized"}
    existing = source_columns(conn, SOURCE_TABLE)
    missing = sorted(required - existing)
    if missing:
        raise RuntimeError(f"public.{SOURCE_TABLE} nao possui as colunas: {missing}")
    normalized = source_columns(conn, NORMALIZED_SOURCE_TABLE)
    normalized_missing = sorted(set(RAW_COLUMNS) - normalized)
    if normalized_missing:
        raise RuntimeError(f"public.{NORMALIZED_SOURCE_TABLE} nao possui as colunas: {normalized_missing}")
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT EXISTS (
                SELECT 1 FROM pg_constraint c
                JOIN pg_class t ON t.oid = c.conrelid
                JOIN pg_namespace n ON n.oid = t.relnamespace
                WHERE n.nspname='public' AND t.relname=%s
                  AND c.contype IN ('u', 'p')
                  AND pg_get_constraintdef(c.oid) LIKE '%%(kind, source_id)%%'
            )
            """,
            (SOURCE_TABLE,),
        )
        has_unique = cur.fetchone()[0]
    if not has_unique:
        raise RuntimeError(f"public.{SOURCE_TABLE} precisa de unicidade em (kind, source_id)")


def normalized_source_count(conn, lower: datetime, upper: datetime) -> int:
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT count(*) FROM public.{NORMALIZED_SOURCE_TABLE}
            WHERE published_at >= %s AND published_at < %s
              AND text_normalized IS NOT NULL AND btrim(text_normalized) <> ''
            """,
            (lower, upper),
        )
        return int(cur.fetchone()[0])


def sync_normalized_period(conn, lower: datetime, upper: datetime) -> int:
    update_columns = [column for column in RAW_COLUMNS if column not in {"kind", "source_id"}]
    with conn.cursor() as cur:
        cur.execute(
            f"""
            INSERT INTO public.{SOURCE_TABLE} ({', '.join(RAW_COLUMNS)})
            SELECT {', '.join(RAW_COLUMNS)}
            FROM public.{NORMALIZED_SOURCE_TABLE}
            WHERE published_at >= %s AND published_at < %s
              AND text_normalized IS NOT NULL AND btrim(text_normalized) <> ''
            ON CONFLICT (kind, source_id) DO UPDATE SET
            {', '.join(f'{column}=EXCLUDED.{column}' for column in update_columns)}
            """,
            (lower, upper),
        )
        copied = cur.rowcount
    conn.commit()
    return copied


def clear_period_results(conn, lower: datetime, upper: datetime) -> int:
    with conn.cursor() as cur:
        cur.execute(
            f"""
            DELETE FROM public.{OUTPUT_TABLE} o
            USING public.{SOURCE_TABLE} s
            WHERE o.original_id=s.id
              AND s.published_at >= %s AND s.published_at < %s
            """,
            (lower, upper),
        )
        deleted = cur.rowcount
    conn.commit()
    return deleted


def remaining_count(conn, lower: datetime, upper: datetime) -> int:
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT count(*)
            FROM public.{SOURCE_TABLE} s
            WHERE s.published_at >= %s AND s.published_at < %s
              AND s.text_normalized IS NOT NULL AND btrim(s.text_normalized) <> ''
              AND NOT EXISTS (
                  SELECT 1 FROM public.{OUTPUT_TABLE} o WHERE o.original_id=s.id
              )
            """,
            (lower, upper),
        )
        return int(cur.fetchone()[0])


def planned_changes(conn, lower: datetime, upper: datetime) -> tuple[int, int]:
    """Retorna insercoes no destino e classificacoes pendentes apos a sincronizacao."""
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT count(*)
            FROM public.{NORMALIZED_SOURCE_TABLE} n
            WHERE n.published_at >= %s AND n.published_at < %s
              AND n.text_normalized IS NOT NULL AND btrim(n.text_normalized) <> ''
              AND NOT EXISTS (
                  SELECT 1 FROM public.{SOURCE_TABLE} s
                  WHERE s.kind=n.kind AND s.source_id=n.source_id
              )
            """,
            (lower, upper),
        )
        new_source_rows = int(cur.fetchone()[0])
        cur.execute(
            f"""
            SELECT count(*)
            FROM public.{NORMALIZED_SOURCE_TABLE} n
            WHERE n.published_at >= %s AND n.published_at < %s
              AND n.text_normalized IS NOT NULL AND btrim(n.text_normalized) <> ''
              AND NOT EXISTS (
                  SELECT 1
                  FROM public.{SOURCE_TABLE} s
                  JOIN public.{OUTPUT_TABLE} o ON o.original_id=s.id
                  WHERE s.kind=n.kind AND s.source_id=n.source_id
              )
            """,
            (lower, upper),
        )
        classification_pending = int(cur.fetchone()[0])
    return new_source_rows, classification_pending


def fetch_period_batch(conn, lower: datetime, upper: datetime, last_id: int, limit: int):
    pk, columns = db.introspect_source(conn)
    mirror = [column["name"] for column in columns if column["name"] != pk]
    select_columns = ", ".join([f"s.{pk}", *[f"s.{column}" for column in mirror]])
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT {select_columns}
            FROM public.{SOURCE_TABLE} s
            WHERE s.id > %s
              AND s.published_at >= %s AND s.published_at < %s
              AND NOT EXISTS (
                  SELECT 1 FROM public.{OUTPUT_TABLE} o WHERE o.original_id=s.id
              )
            ORDER BY s.id
            LIMIT %s
            """,
            (last_id, lower, upper, limit),
        )
        return cur.fetchall(), [pk, *mirror]


def classify_period(lower: datetime, upper: datetime, limit: int | None) -> int:
    if settings.torch_threads:
        torch.set_num_threads(settings.torch_threads)
    device = resolve_device(settings.device)
    binary = EnsembleClassifier(
        repo=settings.binary_repo, revision=settings.binary_revision,
        token=settings.hf_token, device=device, name="binary",
        autocast_bf16=settings.autocast_bf16,
    )
    multilabel = [None]
    processed, last_id = 0, -1
    with db.get_connection() as conn:
        total = remaining_count(conn, lower, upper)
        pk, columns = db.introspect_source(conn)
        mirror = [column["name"] for column in columns if column["name"] != pk]
        insert_sql, _ = db.prepare_insert(mirror, "nothing")
        with tqdm(total=min(total, limit) if limit else total, desc="BERT periodo", unit="reg") as bar:
            while limit is None or processed < limit:
                size = min(settings.fetch_batch_size, limit - processed) if limit else settings.fetch_batch_size
                rows, names = fetch_period_batch(conn, lower, upper, last_id, size)
                if not rows:
                    break
                pipeline.process_batch(conn, binary, multilabel, rows, names, pk, insert_sql, settings.model_batch_size)
                last_id = rows[-1][0]
                processed += len(rows)
                bar.update(len(rows))
    return processed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--desde", default="2026-09-30", help="Data inicial inclusiva (AAAA-MM-DD)")
    parser.add_argument("--ate", default="2026-10-30", help="Data final inclusiva (AAAA-MM-DD)")
    parser.add_argument("--apply", action="store_true", help="Autoriza gravar os resultados BERT")
    parser.add_argument("--replace", action="store_true", help="Apaga e recalcula somente os resultados BERT deste periodo")
    parser.add_argument("--limit", type=int, help="Limite de classificacoes, para smoke")
    args = parser.parse_args()
    start, end = parse_day(args.desde), parse_day(args.ate)
    lower, upper = period_bounds(start, end)
    configure_pipeline()

    with db.get_connection() as conn:
        validate_contract(conn)
        source_rows = normalized_source_count(conn, lower, upper)
        with conn.cursor() as cur:
            cur.execute(f"SELECT count(*) FROM public.{SOURCE_TABLE} WHERE published_at >= %s AND published_at < %s", (lower, upper))
            period_rows = int(cur.fetchone()[0])
        new_source_rows, classification_pending = planned_changes(conn, lower, upper)
    plan: dict[str, Any] = {
        "periodo_inclusivo": [start.isoformat(), end.isoformat()],
        "date_column": "published_at",
        "normalized_source": f"public.{NORMALIZED_SOURCE_TABLE}",
        "normalized_source_records": source_rows,
        "records_already_in_dashboard_source": period_rows,
        "records_to_add_to_dashboard_source": new_source_rows,
        "dashboard_source": f"public.{SOURCE_TABLE}",
        "dashboard_results": f"public.{OUTPUT_TABLE}",
        "records_to_classify_after_sync": classification_pending,
        "apply": args.apply,
    }
    print(plan)
    if not args.apply:
        print("Dry-run concluido. Revise as contagens; execute novamente com --apply para gravar.")
        return 0

    with db.get_connection() as conn:
        copied = sync_normalized_period(conn, lower, upper)
        removed = clear_period_results(conn, lower, upper) if args.replace else 0
    print({"normalized_rows_copied_to_dashboard_source": copied, "old_dashboard_results_deleted": removed})
    processed = classify_period(lower, upper, args.limit)
    print({"classified": processed, "dashboard_results": f"public.{OUTPUT_TABLE}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
