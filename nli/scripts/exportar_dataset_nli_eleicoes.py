"""Exporta BERT + Camadas NLI do recorte eleitoral para CSV UTF-8.

O arquivo contem somente os registros classificados como hate pelo BERT e
inclui o texto, metadados BERT, resultados C3 e resultados C4. Por padrao,
exporta o retrato atual, inclusive linhas cuja C4 ainda esteja pendente.
Use --exigir-camada4-completa para impedir uma exportacao parcial da C4.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["NLI_SOURCE_TABLE"] = "periodo_eleicoes_1_turno_bert"
os.environ["NLI_OUTPUT_TABLE"] = "periodo_eleicoes_1_turno_nli"
os.environ["NLI_SOURCE_ID_COLUMN"] = "original_id"
os.environ["NLI_TEXT_COLUMN"] = "text_normalized"
os.environ["NLI_SOURCE_FILTER"] = "status = 'ok' AND binary_label = 'hate'"

import db

VIEW = "public.v_periodo_eleicoes_1_turno_bert_nli"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida", type=Path, help="Caminho do CSV de saida")
    parser.add_argument(
        "--exigir-camada4-completa",
        action="store_true",
        help="Falha se houver itens hate sem resultado C4 concluido.",
    )
    args = parser.parse_args()

    created_at = datetime.now(timezone.utc)
    with db.connect() as conn:
        with conn.cursor() as cursor:
            cursor.execute("SELECT to_regclass(%s)", (VIEW,))
            if cursor.fetchone()[0] is None:
                raise RuntimeError(f"Visao ausente: {VIEW}. Execute primeiro a Camada 3 com --apply.")
            cursor.execute(
                f"""
                SELECT
                    count(*) AS eligible_hate,
                    count(*) FILTER (WHERE layer3_status='ok') AS layer3_ok,
                    count(*) FILTER (WHERE layer4_status='ok') AS layer4_ok,
                    count(*) FILTER (WHERE layer4_status IS DISTINCT FROM 'ok') AS layer4_not_ok
                FROM {VIEW}
                WHERE status='ok' AND binary_label='hate'
                """
            )
            eligible, c3_ok, c4_ok, c4_not_ok = cursor.fetchone()

        if args.exigir_camada4_completa and c4_not_ok:
            raise RuntimeError(
                f"Camada 4 ainda incompleta: {c4_ok}/{eligible} concluidos; {c4_not_ok} pendentes ou com erro."
            )

        if args.saida:
            output = args.saida.resolve()
        else:
            label = "c4_completa" if c4_not_ok == 0 else "c4_em_andamento"
            output = ROOT / "exports" / f"dataset_nli_eleicoes_{label}_{created_at:%Y%m%dT%H%M%SZ}.csv"
        output.parent.mkdir(parents=True, exist_ok=True)

        copy_sql = f"""
            COPY (
                SELECT *
                FROM {VIEW}
                WHERE status='ok' AND binary_label='hate'
                ORDER BY original_id
            ) TO STDOUT WITH (FORMAT CSV, HEADER TRUE, ENCODING 'UTF8')
        """
        with output.open("w", encoding="utf-8-sig", newline="") as handle:
            with conn.cursor() as cursor:
                cursor.copy_expert(copy_sql, handle)

    manifest = output.with_suffix(".manifest.json")
    manifest.write_text(
        json.dumps(
            {
                "created_at_utc": created_at.isoformat(),
                "source_view": VIEW,
                "filter": "status='ok' AND binary_label='hate'",
                "rows": eligible,
                "layer3_ok": c3_ok,
                "layer4_ok": c4_ok,
                "layer4_not_ok": c4_not_ok,
                "layer4_complete": c4_not_ok == 0,
                "csv": str(output),
                "encoding": "UTF-8 with BOM",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"csv": str(output), "manifest": str(manifest), "rows": eligible, "layer3_ok": c3_ok, "layer4_ok": c4_ok, "layer4_not_ok": c4_not_ok}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
