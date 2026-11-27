"""CLI de entrada da aplicação Radar Ódio v0.1 (BERT)."""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time

from config import settings


def setup_logging(log_file: str) -> None:
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    fmt = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
    handlers = [logging.StreamHandler(sys.stdout)]
    handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=handlers)


def cmd_inspect(_args) -> int:
    """Mostra o schema real da tabela de origem."""
    import db

    with db.get_connection() as conn:
        pk, columns = db.introspect_source(conn)
        print(f"\nOrigem: public.{settings.source_table}")
        print(f"PK detectada: {pk}")
        print("-" * 60)
        for c in columns:
            flag = " [PK]" if c["is_pk"] else (" NOT NULL" if c["notnull"] else "")
            print(f"  {c['name']:<22} {c['coltype']}{flag}")
        import psycopg2

        with conn.cursor() as cur:
            cur.execute(f"SELECT count(*) FROM public.{settings.source_table}")
            print("-" * 60)
            print(f"Total de registros: {cur.fetchone()[0]:,}")
    return 0


def cmd_schema(_args) -> int:
    """Cria a tabela de saída (espelhando a origem) e reporta."""
    import db

    with db.get_connection() as conn:
        info = db.ensure_schema(conn)
        pk = info["pk_col"]
        with conn.cursor() as cur:
            cur.execute(
                "SELECT column_name, data_type FROM information_schema.columns "
                "WHERE table_name=%s AND table_schema='public' ORDER BY ordinal_position",
                (settings.output_table,),
            )
            cols = cur.fetchall()
            cur.execute(f"SELECT count(*) FROM public.{settings.output_table}")
            n = cur.fetchone()[0]
    print(f"\nTabela de saída: public.{settings.output_table}")
    print(f"Colunas criadas: {len(cols)} | linhas atuais: {n:,}")
    for name, dtype in cols:
        print(f"  {name:<40} {dtype}")
    return 0


def cmd_run(args) -> int:
    import db
    import pipeline

    result = pipeline.run(
        limit=args.limit,
        max_rows=args.max_rows,
        retry_errors=args.retry_errors,
        model_batch_size=args.batch_size,
        rebuild_worklist=args.rebuild_worklist,
    )
    print(
        f"\nProcessados: {result['processed']:,} | dispositivo: {result['device']} "
        f"| pendentes antes: {result['remaining_before']:,}"
    )
    return 0


def cmd_balance(args) -> int:
    """Mostra a distribuição por rede social e o plano de balanceamento."""
    import db

    with db.get_connection() as conn:
        plan = db.balance_plan(conn)
        if args.rebuild:
            plan = db.ensure_worklist(conn, rebuild=True)

    if not plan["counts"]:
        print("Nenhum registro analisável encontrado.")
        return 0

    quota = plan["quota"]
    print(f"\nDistribuição por rede social (registros com texto analisável):")
    print("-" * 66)
    print(f"  {'rede':<14}{'disponível':>14}{'será usada':>16}{'% da rede':>14}")
    for plat, n in plan["counts"].items():
        pct = 100.0 * quota / n if n else 0
        print(f"  {plat:<14}{n:>14,}{quota:>16,}{pct:>13.1f}%")
    print("-" * 66)
    print(f"  {'TOTAL':<14}{sum(plan['counts'].values()):>14,}{plan['total']:>16,}")
    print(
        f"\n  Rede limitante (menor grupo): {plan['min']:,}\n"
        f"  Cota por rede: {quota:,}  |  Total a processar: {plan['total']:,}"
        + (f"  |  na seleção: {plan.get('selected', 0):,}" if "selected" in plan else "")
    )
    return 0


def cmd_smoke(args) -> int:
    """Testa os dois modelos com textos de exemplo (sem tocar no banco)."""
    from models import EnsembleClassifier, resolve_device

    device = resolve_device(settings.device)
    print(f"Dispositivo: {device}")

    binary = EnsembleClassifier(
        repo=settings.binary_repo,
        revision=settings.binary_revision,
        token=settings.hf_token,
        device=device,
        name="binary",
    )

    examples = args.texts or [
        "Eu odeio esse povo, todos deveriam sair do meu país agora mesmo!",
        "Bom dia, a reunião de planejamento começa às 9h na sala principal.",
    ]

    print("\n=== Binary ===")
    res = binary.classify(examples)
    for text, r in zip(examples, res):
        print(f"\n[{text[:80]!r}]")
        print(" ", r)

    hate_texts = [t for t, r in zip(examples, res) if r.get("label") == "hate"]
    if hate_texts:
        print("\n=== Multilabel (hate) ===")
        ml = EnsembleClassifier(
            repo=settings.multilabel_repo,
            revision=settings.multilabel_revision,
            token=settings.hf_token,
            device=device,
            name="multilabel",
        )
        mlres = ml.classify(hate_texts)
        for text, r in zip(hate_texts, mlres):
            print(f"\n[{text[:80]!r}]")
            print("  labels:", r["labels"])
            print("  scores:", r["scores"])
    else:
        print("\nNenhum exemplo classificado como hate -> multilabel não executado.")
    return 0


def cmd_progress(args) -> int:
    """Mostra o progresso da análise e a estimativa de tempo restante."""
    import progress as progress_mod

    if not args.watch:
        print(progress_mod.render(progress_mod.one_shot(args.scope)))
        return 0
    return progress_mod.main(
        ["--watch", "--interval", str(args.interval), "--scope", args.scope]
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="radar-odio-bert",
        description="Pipeline de produção Radar Ódio v0.1 (ensemble binário + multilabel).",
    )
    p.add_argument("--log-file", default=os.path.join("logs", "radar_bert.log"))
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("inspect", help="Inspeciona o schema real da tabela de origem.")
    sp.set_defaults(func=cmd_inspect)

    sp = sub.add_parser("schema", help="Cria/mostra a tabela de saída.")
    sp.set_defaults(func=cmd_schema)

    sp = sub.add_parser("run", help="Executa o pipeline sobre a origem.")
    sp.add_argument("--limit", type=int, default=None, help="Processar no máx. N registros.")
    sp.add_argument("--max-rows", type=int, default=None, help="Sinônimo de --limit por execução.")
    sp.add_argument("--retry-errors", action="store_true",
                    help="Reprocessar registros não-ok (atualiza linhas existentes).")
    sp.add_argument("--batch-size", type=int, default=None, help="Batch de inferência do modelo.")
    sp.add_argument("--rebuild-worklist", action="store_true",
                    help="Recria a seleção balanceada por rede social antes de rodar.")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("balance", help="Mostra a distribuição por rede social e o plano.")
    sp.add_argument("--rebuild", action="store_true",
                    help="Recria a seleção balanceada agora.")
    sp.set_defaults(func=cmd_balance)

    sp = sub.add_parser("smoke", help="Testa os modelos com textos de exemplo.")
    sp.add_argument("texts", nargs="*", default=None)
    sp.set_defaults(func=cmd_smoke)

    sp = sub.add_parser("progress", help="Progresso + estimativa de tempo restante.")
    sp.add_argument("--watch", action="store_true", help="Atualiza continuamente.")
    sp.add_argument("--interval", type=float, default=5.0, help="Segundos entre atualizações.")
    sp.add_argument("--scope", choices=["auto", "balanced", "rest", "all"], default="auto",
                    help="Contra qual conjunto medir (auto detecta a etapa atual).")
    sp.set_defaults(func=cmd_progress)

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_file)
    log = logging.getLogger("radar.main")
    log.info(
        "DB=%s origem=%s destino=%s",
        settings.database_url.split("@")[-1],
        settings.source_table,
        settings.output_table,
    )
    t0 = time.perf_counter()
    rc = args.func(args)
    log.info("Tempo total: %.1fs", time.perf_counter() - t0)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
