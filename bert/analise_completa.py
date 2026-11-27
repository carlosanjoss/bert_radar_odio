"""ANÁLISE COMPLETA — BERT em TODOS os dados, num comando só.

Junta as três etapas num script incremental, feito para você rodar de novo
sempre que coletar dados novos:

  1. SINCRONIZA a fonte: normaliza todo o `posts` + `comments` para
     `analise_bert_fonte` (só o que é novo/mudou);
  2. INFERE: roda o BERT (artefatos congelados do v0.1, binário -> multilabel)
     apenas nos registros que ainda não têm resultado;
  3. HIERARQUIA: resolve post raiz, item pai, profundidade e tamanho da thread
     em `analise_bert_full`.

Nada é apagado: a tabela de análise antiga (`analise_bert`, recorte
eleitoral) e as demais continuam intactas.

Uso:
    .venv/Scripts/python.exe analise_completa.py              # completa o que falta
    .venv/Scripts/python.exe analise_completa.py --skip-sync   # só inferência
    .venv/Scripts/python.exe analise_completa.py --so-sync     # só normalização
    .venv/Scripts/python.exe analise_completa.py --desde 2026-10-01
    .venv/Scripts/python.exe analise_completa.py --recompute   # refaz tudo
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time

from config import settings

LOG_FILE = os.path.join("logs", "radar_bert_completa.log")

FONTE_TABLE = "analise_bert_fonte"
DEST_TABLE = "analise_bert_full"


def setup_logging() -> None:
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    fmt = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(LOG_FILE, encoding="utf-8")],
    )


def reuse_previous_results(conn) -> int:
    """Reaproveita resultados já calculados para os mesmos itens.

    Casa a fonte nova com a tabela do recorte eleitoral por (kind, source_id)
    e copia o resultado BERT já existente — economiza a inferência desses
    registros sem recalcular nada.

    Copia TAMBÉM as colunas espelhadas da fonte (kind, platform, textos...),
    senão a linha fica com identidade nula e o pipeline a considera pronta.
    """
    import db

    ana = settings.analysis_table
    pk_col, columns = db.introspect_source(conn)
    mirror_names = [c["name"] for c in columns if c["name"] != pk_col]
    bert_names = db.bert_derived_columns()

    insert_cols = ["original_id"] + mirror_names + bert_names
    select_expr = (
        ["f.id"]
        + [f"f.{c}" for c in mirror_names]
        + [f"b.{c}" for c in bert_names]
    )

    with conn.cursor() as cur:
        cur.execute("SELECT to_regclass('public.periodo_eleicoes_1_turno_bert')")
        if cur.fetchone()[0] is None:
            return 0
        cur.execute(
            f"""
            INSERT INTO public.{ana} ({', '.join(insert_cols)})
            SELECT {', '.join(select_expr)}
            FROM public.{FONTE_TABLE} f
            JOIN public.periodo_eleicoes_1_turno s
              ON s.kind = f.kind AND s.source_id = f.source_id
            JOIN public.periodo_eleicoes_1_turno_bert b
              ON b.original_id = s.id
            ON CONFLICT (original_id) DO NOTHING
            """
        )
        n = cur.rowcount
    conn.commit()
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="analise_completa",
        description="BERT em todos os dados (posts + comments) + hierarquia.",
    )
    ap.add_argument("--skip-sync", action="store_true", help="Não sincroniza a fonte.")
    ap.add_argument("--so-sync", action="store_true", help="Só sincroniza a fonte, sem inferir.")
    ap.add_argument("--recompute", action="store_true", help="Refaz a tabela de análise do zero.")
    ap.add_argument("--no-reuse", action="store_true", help="Não reaproveita resultados anteriores.")
    ap.add_argument("--skip-hierarchy", action="store_true", help="Não resolve a hierarquia.")
    ap.add_argument("--desde", default=None,
                    help="Só registros coletados a partir desta data (AAAA-MM-DD).")
    ap.add_argument("--plataformas", nargs="+", default=None,
                    help="Restringir a estas redes (ex.: youtube twitter).")
    ap.add_argument("--limit", type=int, default=None,
                    help="Limite de registros a inferir nesta execução (teste).")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="Batch de inferência do modelo.")
    args = ap.parse_args(argv)

    setup_logging()
    log = logging.getLogger("radar.completa")

    # A fonte passa a ser a tabela completa; o destino, a tabela de análise.
    settings.source_table = FONTE_TABLE
    settings.output_table = DEST_TABLE
    os.environ["ANALYSIS_TABLE"] = DEST_TABLE
    settings.scope = "all"
    settings.balance_by_platform = False

    print("=" * 68)
    print("  RADAR ÓDIO v0.1 — ANÁLISE COMPLETA (todos os posts + comentários)")
    print("=" * 68)
    print(f"  Fonte normalizada : public.{FONTE_TABLE}")
    print(f"  Tabela de análise : public.{DEST_TABLE}")
    print(f"  Config inferência : threads={settings.torch_threads} "
          f"bucketing={settings.length_bucketing} bf16={settings.autocast_bf16}")
    print("=" * 68)

    t0 = time.perf_counter()

    # ---- 1) sincroniza a fonte -------------------------------------------
    if not args.skip_sync:
        import fonte

        st = fonte.sync_fonte(
            tabela=FONTE_TABLE,
            desde=args.desde,
            plataformas=args.plataformas,
        )
        log.info(
            "Fonte sincronizada: +%d posts, +%d comentários (fonte agora com %s registros) em %.1fs.",
            st["post"], st["comment"], f"{st['total_fonte']:,}", st["segundos"],
        )
        if st["textos_esvaziados"]:
            log.warning("%d texto(s) ficaram vazios após a normalização.",
                        st["textos_esvaziados"])

    if args.so_sync:
        print("\n(--so-sync: parou após a normalização)")
        return 0

    import db
    import pipeline
    import build_analise as ba

    # ---- 2) tabela de análise + reaproveitamento + inferência -----------
    with db.get_connection() as conn:
        ba.create_analysis_table(conn, drop=args.recompute)

    if args.recompute:
        pass
    elif not args.no_reuse:
        with db.get_connection() as conn:
            n = reuse_previous_results(conn)
        if n:
            log.info("Resultados reaproveitados da avaliação anterior: %d registros.", n)

    result = pipeline.run(limit=args.limit, model_batch_size=args.batch_size)
    log.info("Inferência nesta execução: %d registros.", result["processed"])

    # ---- 3) hierarquia ---------------------------------------------------
    if not args.skip_hierarchy:
        with db.get_connection() as conn:
            ba.resolve_hierarchy(conn)
            with conn.cursor() as cur:
                cur.execute(f"ANALYZE public.{DEST_TABLE}")

    with db.get_connection() as conn:
        ba.report(conn)

    print(f"\nTempo total: {(time.perf_counter() - t0)/60:.1f} min")
    print(f"Pronta para análise: public.{DEST_TABLE}")
    print("\nReexecute o mesmo comando quando coletar dados novos — só o que")
    print("faltar será normalizado e inferido.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
