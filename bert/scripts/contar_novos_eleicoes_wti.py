"""Conta comentários eleitorais por plataforma, sem escrever no banco."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import db

PLATFORMS = ("whatsapp", "telegram", "instagram")


def main() -> int:
    lower = datetime(2026, 9, 30, tzinfo=timezone.utc)
    upper = datetime(2026, 10, 31, tzinfo=timezone.utc)
    with db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT platform, count(*)
            FROM public.comments
            WHERE published_at >= %s AND published_at < %s
            GROUP BY platform ORDER BY count(*) DESC
            """,
            (lower, upper),
        )
        all_platforms = [{"platform": platform, "total_periodo": total} for platform, total in cur.fetchall()]
        cur.execute(
            """
            SELECT tablename
            FROM pg_catalog.pg_tables
            WHERE schemaname='public'
              AND (tablename ILIKE '%whatsapp%' OR tablename ILIKE '%telegram%')
            ORDER BY tablename
            """
        )
        candidate_tables = [row[0] for row in cur.fetchall()]
        schemas = {}
        link_stats = {}
        for table in candidate_tables:
            cur.execute(
                """
                SELECT column_name, data_type
                FROM information_schema.columns
                WHERE table_schema='public' AND table_name=%s
                ORDER BY ordinal_position
                """,
                (table,),
            )
            schemas[table] = [{"name": name, "type": data_type} for name, data_type in cur.fetchall()]
            cur.execute(
                f"""
                SELECT
                  count(*) AS links,
                  count(p.id) AS linked_posts,
                  min(p.published_at) AS first_published_at,
                  max(p.published_at) AS last_published_at,
                  min(p.collected_at) AS first_collected_at,
                  max(p.collected_at) AS last_collected_at,
                  array_agg(DISTINCT p.platform ORDER BY p.platform) FILTER (WHERE p.platform IS NOT NULL) AS post_platforms,
                  array_agg(DISTINCT period ORDER BY period) FILTER (WHERE period IS NOT NULL) AS collection_periods
                FROM public.{table} m
                LEFT JOIN public.posts p ON p.id=m.post_id
                LEFT JOIN LATERAL unnest(m.collection_periods) AS period ON TRUE
                """
            )
            links, linked, first_pub, last_pub, first_col, last_col, post_platforms, periods = cur.fetchone()
            link_stats[table] = {
                "links": links, "linked_posts": linked,
                "first_published_at": first_pub.isoformat() if first_pub else None,
                "last_published_at": last_pub.isoformat() if last_pub else None,
                "first_collected_at": first_col.isoformat() if first_col else None,
                "last_collected_at": last_col.isoformat() if last_col else None,
                "post_platforms": post_platforms or [], "collection_periods": periods or [],
            }
            cur.execute(
                f"SELECT count(*), count(DISTINCT post_id) FROM public.{table}"
            )
            raw_links, distinct_posts = cur.fetchone()
            cur.execute(
                f"""
                SELECT period, count(DISTINCT m.post_id)
                FROM public.{table} m
                CROSS JOIN LATERAL unnest(m.collection_periods) AS period
                WHERE period ILIKE 'Eleições%%'
                GROUP BY period ORDER BY period
                """
            )
            link_stats[table]["raw_rows"] = raw_links
            link_stats[table]["distinct_posts"] = distinct_posts
            link_stats[table]["election_collection_distinct_posts"] = [
                {"collection_period": period, "distinct_posts": total}
                for period, total in cur.fetchall()
            ]
        cur.execute(
            """
            SELECT c.platform,
                   count(*) AS total_periodo,
                   count(*) FILTER (
                       WHERE NOT EXISTS (
                           SELECT 1 FROM public.analise_bert_fonte f
                           WHERE f.kind='comment' AND f.source_id=c.id
                             AND f.text_raw IS NOT DISTINCT FROM c.text
                       )
                   ) AS novos_a_normalizar
            FROM public.comments c
            WHERE lower(c.platform) = ANY(%s)
              AND c.published_at >= %s AND c.published_at < %s
            GROUP BY c.platform
            ORDER BY c.platform
            """,
            (list(PLATFORMS), lower, upper),
        )
        rows = [
            {"platform": platform, "total_periodo": total, "novos_a_normalizar": new}
            for platform, total, new in cur.fetchall()
        ]
    print(json.dumps({"selected": rows, "all_platforms": all_platforms, "candidate_tables": candidate_tables, "candidate_schemas": schemas, "link_stats": link_stats}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
