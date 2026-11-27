"""Mostra o progresso NLI eleitoral sem carregar nenhum modelo."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["NLI_SOURCE_TABLE"] = "periodo_eleicoes_1_turno_bert"
os.environ["NLI_OUTPUT_TABLE"] = "periodo_eleicoes_1_turno_nli"
os.environ["NLI_SOURCE_ID_COLUMN"] = "original_id"
os.environ["NLI_TEXT_COLUMN"] = "text_normalized"
os.environ["NLI_SOURCE_FILTER"] = "status = 'ok' AND binary_label = 'hate'"

import db


def main() -> int:
    with db.connect() as conn:
        source = db.validate_source(conn)
        with conn.cursor() as cursor:
            cursor.execute("SELECT to_regclass('public.periodo_eleicoes_1_turno_nli')")
            exists = cursor.fetchone()[0] is not None
        if not exists:
            print(json.dumps({"eligible": source["eligible_records"], "nli_table_exists": False}, ensure_ascii=False, indent=2))
            return 0
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    count(*) FILTER (WHERE layer3_status='ok'),
                    count(*) FILTER (WHERE layer3_status='error'),
                    count(*) FILTER (WHERE layer4_status='ok'),
                    count(*) FILTER (WHERE layer4_status='error'),
                    max(layer3_inferred_at),
                    min(layer4_inferred_at) FILTER (WHERE layer4_status='ok'),
                    max(layer4_inferred_at)
                FROM public.periodo_eleicoes_1_turno_nli
                """
            )
            c3_ok, c3_error, c4_ok, c4_error, c3_last, c4_first, c4_last = cursor.fetchone()
        c4_pending = db.pending_count(conn, 4)
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT count(*), count(DISTINCT s.text_normalized)
                FROM public.periodo_eleicoes_1_turno_bert s
                LEFT JOIN public.periodo_eleicoes_1_turno_nli o ON o.source_id=s.original_id
                WHERE s.status='ok' AND s.binary_label='hate'
                  AND o.layer3_status='ok'
                  AND o.layer4_status IS NULL
                """
            )
            c4_pending_rows, c4_pending_unique_texts = cursor.fetchone()
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT layer4_inferred_at, count(*)
                FROM public.periodo_eleicoes_1_turno_nli
                WHERE layer4_status='ok'
                GROUP BY layer4_inferred_at
                ORDER BY layer4_inferred_at DESC
                LIMIT 6
                """
            )
            recent_batches = [
                {"at": at.isoformat(), "records": count}
                for at, count in cursor.fetchall()
            ]
    print(json.dumps({
        "eligible_hate": source["eligible_records"],
        "layer3_ok": c3_ok,
        "layer3_error": c3_error,
        "layer4_ok": c4_ok,
        "layer4_error": c4_error,
        "layer4_pending": c4_pending,
        "layer4_pending_rows_check": c4_pending_rows,
        "layer4_pending_unique_texts": c4_pending_unique_texts,
        "layer3_last_write": c3_last.isoformat() if c3_last else None,
        "layer4_first_write": c4_first.isoformat() if c4_first else None,
        "layer4_last_write": c4_last.isoformat() if c4_last else None,
        "layer4_recent_batches": recent_batches,
        "runtime": {
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch_threads": torch.get_num_threads(),
        },
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
