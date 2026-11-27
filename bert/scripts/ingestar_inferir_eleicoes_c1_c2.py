"""Normaliza e classifica novos dados eleitorais com as Camadas BERT 1 e 2.

Escopo fixo por padrao: WhatsApp, Telegram e Instagram, filtrados por
published_at. Fluxo: posts/comments -> analise_bert_fonte normalizada ->
periodo_eleicoes_1_turno -> periodo_eleicoes_1_turno_bert (C1/C2).

Sem --apply, apenas apresenta o plano e nao grava no banco.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import db
import pipeline
from config import settings
from fonte import sync_fonte
from models import EnsembleClassifier, resolve_device

PLATFORMS = ("whatsapp", "telegram", "instagram")
SOURCE_TABLE = "periodo_eleicoes_1_turno"
OUTPUT_TABLE = "periodo_eleicoes_1_turno_bert"
NORMALIZED_TABLE = "analise_bert_fonte"
SYNC_COLUMNS = (
    "kind", "source_id", "platform", "content_type", "external_id",
    "post_external_id", "parent_external_id", "author", "title", "url",
    "language", "is_anchor", "published_at", "collected_at", "text_raw",
    "text_normalized", "normalized_at",
)


def parse_day(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def bounds(start: date, end: date) -> tuple[datetime, datetime]:
    if end < start:
        raise ValueError("--ate deve ser igual ou posterior a --desde")
    return (
        datetime.combine(start, datetime.min.time(), tzinfo=timezone.utc),
        datetime.combine(end + timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc),
    )


def configure_bert() -> None:
    settings.source_table = SOURCE_TABLE
    settings.output_table = OUTPUT_TABLE
    settings.scope = "all"
    settings.balance_by_platform = False


def raw_counts(conn, lower: datetime, upper: datetime) -> dict[str, int]:
    result: dict[str, object] = {}
    with conn.cursor() as cur:
        for kind, table in (("posts", "posts"), ("comments", "comments")):
            cur.execute(
                f"""
                SELECT count(*)
                FROM public.{table} r
                WHERE r.platform = ANY(%s)
                  AND r.published_at >= %s AND r.published_at < %s
                """,
                (list(PLATFORMS), lower, upper),
            )
            result[kind] = int(cur.fetchone()[0])
            singular = "post" if kind == "posts" else "comment"
            cur.execute(
                f"""
                SELECT count(*)
                FROM public.{table} r
                WHERE r.platform = ANY(%s)
                  AND r.published_at >= %s AND r.published_at < %s
                  AND NOT EXISTS (
                    SELECT 1 FROM public.{NORMALIZED_TABLE} f
                    WHERE f.kind=%s AND f.source_id=r.id
                      AND f.text_raw IS NOT DISTINCT FROM r.text
                  )
                """,
                (list(PLATFORMS), lower, upper, singular),
            )
            result[f"new_{kind}_to_normalize"] = int(cur.fetchone()[0])
            cur.execute(
                f"""
                SELECT r.platform,
                       count(*) AS total,
                       count(*) FILTER (
                           WHERE NOT EXISTS (
                               SELECT 1 FROM public.{NORMALIZED_TABLE} f
                               WHERE f.kind=%s AND f.source_id=r.id
                                 AND f.text_raw IS NOT DISTINCT FROM r.text
                           )
                       ) AS new_to_normalize
                FROM public.{table} r
                WHERE r.platform = ANY(%s)
                  AND r.published_at >= %s AND r.published_at < %s
                GROUP BY r.platform ORDER BY r.platform
                """,
                (singular, list(PLATFORMS), lower, upper),
            )
            result[f"{kind}_by_platform"] = [
                {"platform": platform, "total": total, "new_to_normalize": new}
                for platform, total, new in cur.fetchall()
            ]
    return result


def plan_counts(conn, lower: datetime, upper: datetime) -> dict[str, int]:
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT count(*)
            FROM public.{NORMALIZED_TABLE} n
            WHERE n.platform = ANY(%s)
              AND n.published_at >= %s AND n.published_at < %s
              AND n.text_normalized IS NOT NULL AND btrim(n.text_normalized) <> ''
            """,
            (list(PLATFORMS), lower, upper),
        )
        normalized_eligible = int(cur.fetchone()[0])
        cur.execute(
            f"""
            SELECT count(*)
            FROM public.{NORMALIZED_TABLE} n
            WHERE n.platform = ANY(%s)
              AND n.published_at >= %s AND n.published_at < %s
              AND n.text_normalized IS NOT NULL AND btrim(n.text_normalized) <> ''
              AND NOT EXISTS (
                SELECT 1 FROM public.{SOURCE_TABLE} s
                WHERE s.kind=n.kind AND s.source_id=n.source_id
              )
            """,
            (list(PLATFORMS), lower, upper),
        )
        new_to_election = int(cur.fetchone()[0])
        cur.execute(
            f"""
            SELECT count(*)
            FROM public.{NORMALIZED_TABLE} n
            WHERE n.platform = ANY(%s)
              AND n.published_at >= %s AND n.published_at < %s
              AND n.text_normalized IS NOT NULL AND btrim(n.text_normalized) <> ''
              AND NOT EXISTS (
                SELECT 1
                FROM public.{SOURCE_TABLE} s
                JOIN public.{OUTPUT_TABLE} o ON o.original_id=s.id
                WHERE s.kind=n.kind AND s.source_id=n.source_id
              )
            """,
            (list(PLATFORMS), lower, upper),
        )
        c1_c2_pending_after_sync = int(cur.fetchone()[0])
    return {
        "normalized_eligible": normalized_eligible,
        "new_to_election_table": new_to_election,
        "c1_c2_pending_after_sync": c1_c2_pending_after_sync,
    }


def sync_to_election(conn, lower: datetime, upper: datetime, normalized_since: datetime) -> int:
    updates = [column for column in SYNC_COLUMNS if column not in {"kind", "source_id"}]
    with conn.cursor() as cur:
        cur.execute(
            f"""
            INSERT INTO public.{SOURCE_TABLE} ({', '.join(SYNC_COLUMNS)})
            SELECT {', '.join(SYNC_COLUMNS)}
            FROM public.{NORMALIZED_TABLE}
            WHERE platform = ANY(%s)
              AND published_at >= %s AND published_at < %s
              AND normalized_at >= %s
              AND text_normalized IS NOT NULL AND btrim(text_normalized) <> ''
            ON CONFLICT (kind, source_id) DO UPDATE SET
              {', '.join(f'{column}=EXCLUDED.{column}' for column in updates)}
            """,
            (list(PLATFORMS), lower, upper, normalized_since),
        )
        affected = cur.rowcount
    conn.commit()
    return affected


def invalidate_stale_bert(conn, lower: datetime, upper: datetime, normalized_since: datetime) -> int:
    """Remove só inferências de itens normalizados nesta execução incremental."""
    with conn.cursor() as cur:
        cur.execute(
            f"""
            DELETE FROM public.{OUTPUT_TABLE} o
            USING public.{SOURCE_TABLE} s
            WHERE o.original_id=s.id
              AND s.platform = ANY(%s)
              AND s.published_at >= %s AND s.published_at < %s
              AND s.normalized_at >= %s
            """,
            (list(PLATFORMS), lower, upper, normalized_since),
        )
        removed = cur.rowcount
    conn.commit()
    return removed


def fetch_batch(conn, lower: datetime, upper: datetime, last_id: int, limit: int):
    pk, columns = db.introspect_source(conn)
    mirror = [column["name"] for column in columns if column["name"] != pk]
    select_columns = ", ".join([f"s.{pk}", *[f"s.{column}" for column in mirror]])
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT {select_columns}
            FROM public.{SOURCE_TABLE} s
            WHERE s.{pk} > %s
              AND s.platform = ANY(%s)
              AND s.published_at >= %s AND s.published_at < %s
              AND s.text_normalized IS NOT NULL AND btrim(s.text_normalized) <> ''
              AND NOT EXISTS (
                SELECT 1 FROM public.{OUTPUT_TABLE} o WHERE o.original_id=s.{pk}
              )
            ORDER BY s.{pk}
            LIMIT %s
            """,
            (last_id, list(PLATFORMS), lower, upper, limit),
        )
        return cur.fetchall(), [pk, *mirror]


def count_pending(conn, lower: datetime, upper: datetime) -> int:
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT count(*) FROM public.{SOURCE_TABLE} s
            WHERE s.platform = ANY(%s)
              AND s.published_at >= %s AND s.published_at < %s
              AND s.text_normalized IS NOT NULL AND btrim(s.text_normalized) <> ''
              AND NOT EXISTS (SELECT 1 FROM public.{OUTPUT_TABLE} o WHERE o.original_id=s.id)
            """,
            (list(PLATFORMS), lower, upper),
        )
        return int(cur.fetchone()[0])


def classify_c1_c2(lower: datetime, upper: datetime, limit: int | None) -> int:
    if settings.torch_threads:
        torch.set_num_threads(settings.torch_threads)
    device = resolve_device(settings.device)
    binary = EnsembleClassifier(settings.binary_repo, settings.binary_revision, settings.hf_token, device, "binary", settings.autocast_bf16)
    multilabel: list[EnsembleClassifier | None] = [None]
    processed, last_id = 0, -1
    with db.get_connection() as conn:
        db.ensure_schema(conn)
        total = count_pending(conn, lower, upper)
        pk, columns = db.introspect_source(conn)
        mirror = [column["name"] for column in columns if column["name"] != pk]
        insert_sql, _ = db.prepare_insert(mirror, "nothing")
        with tqdm(total=min(total, limit) if limit else total, desc="BERT C1+C2 novos", unit="reg", dynamic_ncols=True) as bar:
            while limit is None or processed < limit:
                size = min(settings.fetch_batch_size, limit - processed) if limit else settings.fetch_batch_size
                rows, names = fetch_batch(conn, lower, upper, last_id, size)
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
    parser.add_argument("--ate", default="2026-11-03", help="Data final inclusiva (AAAA-MM-DD)")
    parser.add_argument("--apply", action="store_true", help="Autoriza normalizar, inserir e inferir")
    parser.add_argument("--limit", type=int, help="Limita C1/C2 para smoke")
    args = parser.parse_args()
    start, end = parse_day(args.desde), parse_day(args.ate)
    lower, upper = bounds(start, end)
    configure_bert()

    with db.get_connection() as conn:
        raw = raw_counts(conn, lower, upper)
        before = plan_counts(conn, lower, upper)
    plan = {
        "periodo_inclusivo": [start.isoformat(), end.isoformat()],
        "date_column": "published_at",
        "platforms": list(PLATFORMS),
        "raw": raw,
        "before": before,
        "apply": args.apply,
    }
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    if not args.apply:
        print("Dry-run concluído: nenhum dado foi normalizado, inserido ou classificado.")
        return 0

    normalization_started = datetime.now(timezone.utc)
    normalization = sync_fonte(
        tabela=NORMALIZED_TABLE,
        desde=start.isoformat(),
        ate=end.isoformat(),
        plataformas=list(PLATFORMS),
        date_column="published_at",
    )
    with db.get_connection() as conn:
        synced = sync_to_election(conn, lower, upper, normalization_started)
        invalidated = invalidate_stale_bert(conn, lower, upper, normalization_started)
    classified = classify_c1_c2(lower, upper, args.limit)
    print(json.dumps({
        "normalization": normalization,
        "rows_upserted_to_periodo_eleicoes_1_turno": synced,
        "stale_bert_results_invalidated": invalidated,
        "classified_c1_c2": classified,
        "bert_destination": f"public.{OUTPUT_TABLE}",
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
