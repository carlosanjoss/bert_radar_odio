"""Executa as Camadas NLI 3/4 somente nos itens eleitorais marcados como hate.

Origem:
  public.periodo_eleicoes_1_turno_bert
Filtro:
  status='ok' AND binary_label='hate'
Destino NLI:
  public.periodo_eleicoes_1_turno_nli
Visao combinada para consumo posterior pelo dashboard:
  public.v_periodo_eleicoes_1_turno_bert_nli

Por seguranca, a execucao padrao apenas audita as contagens. Use --apply para
criar/atualizar o destino e executar a inferencia.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def configure_environment() -> None:
    """Configura o recorte antes de importar os modulos que leem Settings."""
    os.environ["NLI_SOURCE_TABLE"] = "periodo_eleicoes_1_turno_bert"
    os.environ["NLI_OUTPUT_TABLE"] = "periodo_eleicoes_1_turno_nli"
    os.environ["NLI_SOURCE_ID_COLUMN"] = "original_id"
    os.environ["NLI_TEXT_COLUMN"] = "text_normalized"
    os.environ["NLI_SOURCE_FILTER"] = "status = 'ok' AND binary_label = 'hate'"


def ensure_combined_view(conn) -> None:
    """Expõe BERT e NLI juntos, preservando as tabelas de cada pipeline."""
    with conn.cursor() as cursor:
        cursor.execute(
            """
            CREATE OR REPLACE VIEW public.v_periodo_eleicoes_1_turno_bert_nli AS
            SELECT
                b.*,
                n.layer3_label,
                n.layer3_confidence,
                n.layer3_probabilities,
                n.layer3_decision,
                n.layer3_protocol,
                n.layer3_status,
                n.layer3_error,
                n.layer3_inferred_at,
                n.layer4_labels,
                n.layer4_details,
                n.layer4_decision,
                n.layer4_hypothesis_set,
                n.layer4_model_revision,
                n.layer4_status,
                n.layer4_error,
                n.layer4_inferred_at,
                n.updated_at AS nli_updated_at
            FROM public.periodo_eleicoes_1_turno_bert b
            LEFT JOIN public.periodo_eleicoes_1_turno_nli n
              ON n.source_id = b.original_id
            """
        )
    conn.commit()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Autoriza criar o destino e executar o NLI")
    parser.add_argument(
        "--camadas",
        choices=("c3", "c4", "todas"),
        default="todas",
        help="Camada a executar depois da auditoria (padrao: todas)",
    )
    parser.add_argument("--limit", type=int, help="Limite para smoke; nao use em producao")
    args = parser.parse_args()

    configure_environment()
    import db
    from pipeline import run_layer3, run_layer4

    with db.connect() as conn:
        source = db.validate_source(conn)
        source["source_filter"] = "status = 'ok' AND binary_label = 'hate'"
        if not args.apply:
            print(json.dumps({
                "apply": False,
                "source": source,
                "nli_output_table": "public.periodo_eleicoes_1_turno_nli",
                "combined_view": "public.v_periodo_eleicoes_1_turno_bert_nli",
                "message": "Dry-run: nenhum dado foi gravado. Execute com --apply para classificar.",
            }, ensure_ascii=False, indent=2))
            return 0
        db.ensure_schema(conn)
        ensure_combined_view(conn)
        before = db.progress(conn)

    result: dict[str, object] = {"before": before}
    if args.camadas in {"c3", "todas"}:
        result["layer3_processed"] = run_layer3(args.limit)
    if args.camadas in {"c4", "todas"}:
        result["layer4_processed"] = run_layer4(args.limit)

    with db.connect() as conn:
        ensure_combined_view(conn)
        result["after"] = db.progress(conn)
    result["nli_output_table"] = "public.periodo_eleicoes_1_turno_nli"
    result["combined_view"] = "public.v_periodo_eleicoes_1_turno_bert_nli"
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
