"""Tabela dedicada de ANÁLISE: BERT sobre TODA a base + hierarquia resolvida.

Cria e popula uma tabela separada (padrão:
`periodo_eleicoes_1_turno_bert_analise`) para você tirar as análises. Ela
contém, por registro:

  * a identidade/hierarquia BRUTA da origem (kind, external_id,
    post_external_id, parent_external_id, source_id, platform, ...);
  * a hierarquia RESOLVIDA (root_post_id, parent_id, hierarchy_depth,
    thread_size);
  * o resultado do BERT seguindo as regras congeladas do v0.1
    (binário -> multilabel apenas quando `hate`), com os 10 scores;
  * campos derivados para análise (is_hate, n_hate_types).

Passos:
  1. cria a tabela de análise (se não existir);
  2. reaproveita os resultados já calculados pela avaliação principal
     (rápido, sem recomputar);
  3. roda o BERT apenas nos registros que ainda faltam (mesmo motor,
     mesmas regras, retomável);
  4. resolve toda a hierarquia (post raiz, item pai, profundidade, tamanho
     da thread) e grava os campos derivados.

Uso:
    .venv/Scripts/python.exe build_analise.py                 # completa o que falta
    .venv/Scripts/python.exe build_analise.py --recompute     # refaz tudo do zero
    .venv/Scripts/python.exe build_analise.py --no-copy       # não reaproveita nada
    .venv/Scripts/python.exe build_analise.py --skip-hierarchy
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from typing import List, Tuple

from config import settings

LOG_FILE = os.path.join("logs", "radar_bert_analise.log")


def setup_logging() -> None:
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    fmt = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(LOG_FILE, encoding="utf-8")],
    )


# --------------------------------------------------------------------- DDL
def _mirror_columns(conn) -> Tuple[str, str, List[dict]]:
    import db

    pk, cols = db.introspect_source(conn)
    mirror = [c for c in cols if c["name"] != pk]
    pk_type = next(c["coltype"] for c in cols if c["name"] == pk)
    return pk, pk_type, mirror


def create_analysis_table(conn, drop: bool) -> None:
    import db

    pk, pk_type, mirror = _mirror_columns(conn)
    ana = settings.analysis_table
    src = settings.source_table

    col_defs = [
        "bert_row_id BIGSERIAL PRIMARY KEY",
        f"original_id {pk_type} NOT NULL UNIQUE "
        f"REFERENCES public.{src}({pk}) ON DELETE CASCADE",
    ]
    col_defs += [f'{c["name"]} {c["coltype"]}' for c in mirror]
    col_defs += db._bert_columns_ddl()
    col_defs += [
        # --- hierarquia resolvida ---
        "root_post_id BIGINT",
        "root_post_external_id TEXT",
        "parent_id BIGINT",
        "hierarchy_depth SMALLINT",
        "thread_size INTEGER",
        # --- derivados para análise ---
        "is_hate BOOLEAN",
        "n_hate_types SMALLINT",
    ]

    with conn.cursor() as cur:
        if drop:
            cur.execute(f"DROP TABLE IF EXISTS public.{ana}")
        cur.execute(
            f"CREATE TABLE IF NOT EXISTS public.{ana} (\n  "
            + ",\n  ".join(col_defs)
            + "\n)"
        )
        # índices que aceleram a resolução da hierarquia
        cur.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{ana}_plat_ext "
            f"ON public.{ana} ({settings.platform_column}, "
            f"{settings.external_id_column})"
        )
        cur.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{ana}_plat_postext "
            f"ON public.{ana} ({settings.platform_column}, "
            f"{settings.post_external_id_column})"
        )
        cur.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{ana}_plat_parentext "
            f"ON public.{ana} ({settings.platform_column}, "
            f"{settings.parent_external_id_column})"
        )
    conn.commit()
    logging.getLogger("radar.analise").info(
        "Tabela de análise pronta: public.%s", ana
    )


def copy_existing_results(conn, from_table: str) -> int:
    """Reaproveita os resultados já calculados (mesmas colunas espelhadas)."""
    import db

    pk, _pk_type, mirror = _mirror_columns(conn)
    mirror_names = [c["name"] for c in mirror]
    bert_names = db.bert_derived_columns()
    cols = mirror_names + bert_names

    ana = settings.analysis_table
    with conn.cursor() as cur:
        cur.execute(f"SELECT to_regclass(%s)", (f"public.{from_table}",))
        if cur.fetchone()[0] is None:
            return 0
        col_list = ", ".join(cols)
        cur.execute(
            f"INSERT INTO public.{ana} (original_id, {col_list}) "
            f"SELECT original_id, {col_list} FROM public.{from_table} "
            f"ON CONFLICT (original_id) DO NOTHING"
        )
        n = cur.rowcount
    conn.commit()
    return n


# ------------------------------------------------------------- hierarquia
def resolve_hierarchy(conn) -> None:
    import db

    ana = settings.analysis_table
    kind = settings.kind_column
    ext = settings.external_id_column
    pext = settings.post_external_id_column
    parext = settings.parent_external_id_column
    plat = settings.platform_column
    log = logging.getLogger("radar.analise")

    with conn.cursor() as cur:
        log.info("Resolvendo hierarquia...")

        # 1) posts são a raiz de si mesmos
        cur.execute(
            f"""
            UPDATE public.{ana}
            SET root_post_id = original_id,
                root_post_external_id = {ext},
                parent_id = NULL,
                hierarchy_depth = 0
            WHERE {kind} = 'post'
            """
        )
        log.info("   posts marcados como raiz: %d", cur.rowcount)

        # 2) comentário -> post raiz (por platform + post_external_id)
        cur.execute(
            f"""
            UPDATE public.{ana} a
            SET root_post_id = p.original_id,
                root_post_external_id = p.{ext},
                parent_id = p.original_id,
                hierarchy_depth = 1
            FROM public.{ana} p
            WHERE a.{kind} = 'comment'
              AND a.{pext} IS NOT NULL AND a.{pext} <> ''
              AND p.{kind} = 'post'
              AND p.{plat} = a.{plat}
              AND p.{ext} = a.{pext}
            """
        )
        log.info("   comentários ligados ao post raiz: %d", cur.rowcount)

        # 3) comentário -> comentário pai (respostas aninhadas)
        cur.execute(
            f"""
            UPDATE public.{ana} a
            SET parent_id = c.original_id
            FROM public.{ana} c
            WHERE a.{kind} = 'comment'
              AND a.{parext} IS NOT NULL AND a.{parext} <> ''
              AND c.{kind} = 'comment'
              AND c.{plat} = a.{plat}
              AND c.{ext} = a.{parext}
            """
        )
        log.info("   respostas ligadas ao comentário pai: %d", cur.rowcount)

        # 4) profundidade e raiz REAIS (recursiva), cobrindo também threads
        #    órfãs (cujo post raiz não está na base): o topo da própria
        #    cadeia vira a raiz.
        cur.execute(
            f"""
            WITH RECURSIVE d AS (
                -- posts são raiz de si mesmos
                SELECT original_id, original_id AS troot, 0::smallint AS depth
                FROM public.{ana}
                WHERE {kind} = 'post'
                UNION ALL
                -- comentários sem pai (ou cujo pai não está na base) são topo
                SELECT a.original_id, a.original_id, 1::smallint
                FROM public.{ana} a
                WHERE a.{kind} = 'comment'
                  AND (
                      a.parent_id IS NULL
                      OR NOT EXISTS (
                          SELECT 1 FROM public.{ana} p
                          WHERE p.original_id = a.parent_id
                      )
                  )
                UNION ALL
                -- descendentes herdam a raiz do ancestral
                SELECT a.original_id, d.troot, (d.depth + 1)::smallint
                FROM public.{ana} a
                JOIN d ON a.parent_id = d.original_id
                WHERE a.{kind} = 'comment' AND d.depth < 50
            )
            UPDATE public.{ana} a
            SET hierarchy_depth = d.depth,
                root_post_id = d.troot
            FROM d
            WHERE d.original_id = a.original_id
            """
        )
        log.info("   profundidade/raiz calculadas: %d", cur.rowcount)

        # 4b) external_id da raiz (para casar com a nomenclatura original)
        cur.execute(
            f"""
            UPDATE public.{ana} a
            SET root_post_external_id = r.{ext}
            FROM public.{ana} r
            WHERE r.original_id = a.root_post_id
            """
        )

        # 4c) rede de segurança: qualquer comentário ainda sem profundidade
        cur.execute(
            f"""
            UPDATE public.{ana}
            SET hierarchy_depth = 1
            WHERE {kind} = 'comment' AND hierarchy_depth IS NULL
            """
        )

        # 5) tamanho da thread (itens que compartilham o mesmo post raiz)
        cur.execute(
            f"""
            UPDATE public.{ana} a
            SET thread_size = t.n
            FROM (
                SELECT root_post_id, count(*) AS n
                FROM public.{ana}
                GROUP BY root_post_id
            ) t
            WHERE a.root_post_id = t.root_post_id
            """
        )

        # 6) campos derivados para análise
        cur.execute(
            f"""
            UPDATE public.{ana}
            SET is_hate = (binary_label = 'hate'),
                n_hate_types = COALESCE(cardinality(multilabel_labels), 0)::smallint
            """
        )

        # 7) índices de consulta/analise
        cur.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{ana}_root_post "
            f"ON public.{ana} (root_post_id)"
        )
        cur.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{ana}_parent "
            f"ON public.{ana} (parent_id)"
        )
        cur.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{ana}_kind "
            f"ON public.{ana} ({kind})"
        )
        cur.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{ana}_is_hate "
            f"ON public.{ana} (is_hate)"
        )
        cur.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{ana}_multilabel "
            f"ON public.{ana} USING gin (multilabel_labels)"
        )
    conn.commit()
    log.info("Hierarquia resolvida.")


# --------------------------------------------------------------- relatório
def report(conn) -> None:
    ana = settings.analysis_table
    src = settings.source_table
    with conn.cursor() as cur:
        cur.execute(f"SELECT count(*) FROM public.{src}")
        origem = cur.fetchone()[0]
        cur.execute(f"SELECT count(*) FROM public.{ana}")
        total = cur.fetchone()[0]
        cur.execute(
            f"SELECT count(*) FROM public.{src} s WHERE NOT EXISTS "
            f"(SELECT 1 FROM public.{ana} a WHERE a.original_id = s.{settings.id_column})"
        )
        faltando = cur.fetchone()[0]
        cur.execute(
            f"SELECT count(*) FILTER (WHERE is_hate), "
            f"count(*) FILTER (WHERE {settings.kind_column}='post'), "
            f"count(*) FILTER (WHERE {settings.kind_column}='comment'), "
            f"count(DISTINCT root_post_id), max(hierarchy_depth), max(thread_size) "
            f"FROM public.{ana}"
        )
        hate, posts, comments, threads, maxdepth, maxthread = cur.fetchone()
        cur.execute(
            f"SELECT status, count(*) FROM public.{ana} GROUP BY status ORDER BY 2 DESC"
        )
        status = cur.fetchall()
        cur.execute(
            f"SELECT {settings.platform_column}, count(*), "
            f"count(*) FILTER (WHERE is_hate) FROM public.{ana} "
            f"GROUP BY 1 ORDER BY 2 DESC"
        )
        plat = cur.fetchall()
        cur.execute(
            f"SELECT hierarchy_depth, count(*) FROM public.{ana} "
            f"GROUP BY 1 ORDER BY 1"
        )
        depth = cur.fetchall()

    print("\n" + "=" * 66)
    print(f"  TABELA DE ANÁLISE: public.{ana}")
    print("=" * 66)
    print(f"  Origem: {origem:,} | na análise: {total:,} | faltando: {faltando:,}")
    print(f"  Posts: {posts:,} | Comentários: {comments:,} | Threads: {threads:,}")
    print(f"  Profundidade máx: {maxdepth} | Maior thread: {maxthread:,} itens")
    print(f"  Hate: {hate:,} ({100.0*hate/max(total,1):.2f}%)")
    print("\n  --- status ---")
    for s, n in status:
        print(f"    {s:<10}: {n:,}")
    print("\n  --- por rede (total / hate) ---")
    for p, n, h in plat:
        print(f"    {str(p):<12}: {n:>8,}  |  hate: {h:>6,}")
    print("\n  --- por profundidade da hierarquia ---")
    for d, n in depth:
        print(f"    nível {d}: {n:,}")
    print("=" * 66)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="build_analise",
        description="Cria a tabela dedicada de análise (BERT sobre tudo + hierarquia).",
    )
    ap.add_argument("--recompute", action="store_true",
                    help="Recria a tabela e refaz TODA a inferência do zero.")
    ap.add_argument("--no-copy", action="store_true",
                    help="Não reaproveita resultados já calculados.")
    ap.add_argument("--skip-hierarchy", action="store_true",
                    help="Não resolve a hierarquia.")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="Batch de inferência do modelo.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Limite de registros a inferir nesta execução.")
    args = ap.parse_args(argv)

    setup_logging()
    log = logging.getLogger("radar.analise")

    import db
    import pipeline

    # O motor de inferência passa a escrever na tabela de ANÁLISE.
    origem_tabela_resultado = settings.output_table
    settings.output_table = settings.analysis_table
    settings.scope = "all"           # avalia TUDO, sem balanceamento
    settings.balance_by_platform = False

    print("=" * 66)
    print("  RADAR ÓDIO v0.1 — Tabela dedicada de ANÁLISE")
    print("=" * 66)
    print(f"  Origem           : public.{settings.source_table}")
    print(f"  Tabela de análise: public.{settings.analysis_table}")
    print(f"  Reaproveitar     : {not (args.no_copy or args.recompute)}")
    print(f"  Config inferência: threads={settings.torch_threads} "
          f"bucketing={settings.length_bucketing} bf16={settings.autocast_bf16}")
    print("=" * 66)

    t0 = time.perf_counter()

    with db.get_connection() as conn:
        create_analysis_table(conn, drop=args.recompute)

    if not (args.no_copy or args.recompute):
        with db.get_connection() as conn:
            n = copy_existing_results(conn, origem_tabela_resultado)
        log.info("Resultados reaproveitados de public.%s: %d registros.",
                 origem_tabela_resultado, n)

    # Roda o BERT apenas nos registros que ainda faltam na tabela de análise.
    result = pipeline.run(
        limit=args.limit,
        model_batch_size=args.batch_size,
    )
    log.info("Inferência nesta execução: %d registros.", result["processed"])

    if not args.skip_hierarchy:
        with db.get_connection() as conn:
            resolve_hierarchy(conn)
            with conn.cursor() as cur:
                cur.execute(f"ANALYZE public.{settings.analysis_table}")

    with db.get_connection() as conn:
        report(conn)

    print(f"\nTempo total: {(time.perf_counter() - t0)/60:.1f} min")
    print(f"Tabela pronta para análise: public.{settings.analysis_table}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
