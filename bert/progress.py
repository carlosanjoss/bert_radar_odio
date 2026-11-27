"""Monitor de progresso do pipeline BERT.

Mostra, em tempo real, quantos registros já foram analisados, a taxa de
processamento (registros/s) e a estimativa de tempo restante (ETA).

Uso:
    .venv/Scripts/python.exe progress.py            # visão única
    .venv/Scripts/python.exe progress.py --watch    # atualiza a cada 5s
    .venv/Scripts/python.exe progress.py --watch --interval 10
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

import db
from config import settings


# ---------------------------------------------------------------- formatação
def fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def fmt_duration(seconds: Optional[float]) -> str:
    if seconds is None or seconds < 0 or seconds != seconds:  # None / NaN / inf
        return "—"
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    m, s = divmod(seconds, 60)
    if m < 60:
        return f"{m}min {s:02d}s"
    h, m = divmod(m, 60)
    if h < 24:
        return f"{h}h {m:02d}min"
    d, h = divmod(h, 24)
    return f"{d}d {h:02d}h"


def humanize_ago(ts: Optional[datetime]) -> str:
    if ts is None:
        return "—"
    now = datetime.now(timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    secs = (now - ts).total_seconds()
    if secs < 90:
        return f"há {int(secs)}s"
    return f"há {fmt_duration(secs)}"


def bar(pct: float, width: int = 40) -> str:
    filled = int(round(width * pct / 100))
    filled = max(0, min(width, filled))
    return "[" + "█" * filled + "░" * (width - filled) + "]"


# ---------------------------------------------------------------- consultas
def _rate_from_batches(batches) -> Optional[float]:
    """Taxa (reg/s) a partir de grupos (timestamp_de_commit, n_registros).

    O lote mais antigo é descontado porque ocorre 'instantaneamente' no
    instante inicial do intervalo.
    """
    if not batches or len(batches) < 2:
        return None
    newest, oldest = batches[0][0], batches[-1][0]
    span = (newest - oldest).total_seconds()
    if span <= 0:
        return None
    total = sum(c for _, c in batches)
    effective = total - batches[-1][1]
    if effective <= 0:
        return None
    return effective / span


def collect_stats(conn, scope: str = "auto") -> dict:
    out = settings.output_table
    src = settings.source_table
    pk = settings.id_column

    stats: dict = {}
    with conn.cursor() as cur:
        total = None
        used_worklist = False
        cur.execute(f"SELECT count(*) FROM public.{src}")
        source_total = cur.fetchone()[0]
        worklist_total = 0
        cur.execute("SELECT to_regclass(%s)", (f"public.{settings.worklist_table}",))
        if cur.fetchone()[0] is not None:
            cur.execute(f"SELECT count(*) FROM public.{settings.worklist_table}")
            worklist_total = cur.fetchone()[0]

        # Processados = qualquer linha já gravada na saída (ok/empty/error).
        cur.execute(f"SELECT count(*) FROM public.{out}")
        processed_raw = cur.fetchone()[0]

        # Escopo: define contra qual total medir.
        eff = scope
        if eff == "auto":
            if not worklist_total:
                eff = "all"
            elif processed_raw <= worklist_total:
                eff = "balanced"
            else:
                eff = "rest"
        if eff == "balanced":
            stats["total_source"] = worklist_total or source_total
            stats["processed"] = min(processed_raw, worklist_total) if worklist_total else processed_raw
            stats["scope_label"] = "balanceada por rede social"
            used_worklist = True
        elif eff == "rest":
            stats["total_source"] = max(0, source_total - worklist_total)
            stats["processed"] = max(0, processed_raw - worklist_total)
            stats["scope_label"] = "RESTANTE (fora da seleção balanceada)"
        else:
            stats["total_source"] = source_total
            stats["processed"] = processed_raw
            stats["scope_label"] = "base inteira (sem balanceamento)"
        stats["balanced"] = used_worklist

        # Filtro de escopo para os detalhamentos (status / por rede).
        wl = settings.worklist_table
        if eff == "balanced":
            scope_filter = (
                f" AND EXISTS (SELECT 1 FROM public.{wl} w "
                f"WHERE w.original_id = o.original_id)"
            )
        elif eff == "rest":
            scope_filter = (
                f" AND NOT EXISTS (SELECT 1 FROM public.{wl} w "
                f"WHERE w.original_id = o.original_id)"
            )
        else:
            scope_filter = ""

        # Breakdown por status
        cur.execute(
            f"SELECT status, count(*) FROM public.{out} o "
            f"WHERE true{scope_filter} GROUP BY status"
        )
        stats["status"] = {r[0]: r[1] for r in cur.fetchall()}

        # Progresso por rede social (a tabela de saída espelha `platform`).
        cur.execute(
            f"SELECT o.{settings.platform_column}, count(*) FROM public.{out} o "
            f"WHERE true{scope_filter} "
            f"GROUP BY o.{settings.platform_column} "
            f"ORDER BY count(*) DESC"
        )
        stats["by_platform"] = cur.fetchall()

        # Cada 'inferred_at' corresponde a um commit de lote (now() é por transação).
        # Usamos os lotes para estimar a taxa de forma robusta.
        cur.execute(
            f"""
            SELECT inferred_at, count(*) AS c
            FROM public.{out} o
            WHERE true{scope_filter}
            GROUP BY inferred_at
            ORDER BY inferred_at DESC
            """
        )
        batches = cur.fetchall()  # [(ts, n), ...] do mais recente ao mais antigo

        # Taxa recente: últimas 20 transações.
        rate_recent = _rate_from_batches(batches[:20])
        # Taxa média: todas as transações.
        rate_overall = _rate_from_batches(batches)

        # Fallback: latência média por registro (ms) das últimas 1000 linhas.
        cur.execute(
            f"""
            SELECT avg(processing_time_ms)
            FROM (
                SELECT o.processing_time_ms
                FROM public.{out} o
                WHERE true{scope_filter}
                ORDER BY o.bert_row_id DESC
                LIMIT 1000
            ) t
            WHERE processing_time_ms IS NOT NULL AND processing_time_ms > 0
            """
        )
        avg_ms = cur.fetchone()[0]
        rate_fallback = (1000.0 / float(avg_ms)) if avg_ms else None

        if rate_recent is None:
            rate_recent = rate_fallback
        if rate_overall is None:
            rate_overall = rate_fallback

        stats["rate_recent"] = rate_recent
        stats["rate_overall"] = rate_overall
        stats["batch_count"] = len(batches)
        stats["last_row_at"] = batches[0][0] if batches else None
        stats["first_row_at"] = batches[-1][0] if batches else None
        stats["running"] = _is_running(conn)

    stats["remaining"] = max(0, stats["total_source"] - stats["processed"])
    stats["pct"] = (
        100.0 * stats["processed"] / stats["total_source"]
        if stats["total_source"]
        else 0.0
    )
    return stats


def _is_running(conn) -> bool:
    """Considera em execução se a última linha foi gravada há menos de 90s."""
    out = settings.output_table
    with conn.cursor() as cur:
        cur.execute(f"SELECT max(inferred_at) FROM public.{out}")
        last = cur.fetchone()[0]
    if last is None:
        return False
    if last.tzinfo is None:
        last = last.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - last).total_seconds() < 90


def estimate_eta(stats: dict) -> Optional[float]:
    rate = stats.get("rate_recent") or stats.get("rate_overall")
    if not rate or rate <= 0:
        return None
    return stats["remaining"] / rate


# ---------------------------------------------------------------- render
def render(stats: dict) -> str:
    total = stats["total_source"]
    processed = stats["processed"]
    remaining = stats["remaining"]
    pct = stats["pct"]
    st = stats["status"]

    ok = st.get("ok", 0)
    empty = st.get("empty", 0)
    error = st.get("error", 0)
    pending = st.get("pending", 0)

    eta = estimate_eta(stats)
    rate_r = stats.get("rate_recent")
    rate_o = stats.get("rate_overall")

    lines = []
    lines.append("=" * 64)
    lines.append("  RADAR ÓDIO v0.1 — Progresso da análise BERT")
    lines.append("=" * 64)
    lines.append(f"  Tabela origem : public.{settings.source_table}")
    lines.append(f"  Tabela destino: public.{settings.output_table}")
    lines.append(f"  Escopo        : {stats.get('scope_label', '?')}")
    lines.append("")
    lines.append(f"  {bar(pct)}  {pct:6.2f}%")
    lines.append("")
    lines.append(f"  Total na origem     : {fmt_int(total)}")
    lines.append(f"  Já analisados       : {fmt_int(processed)}")
    lines.append(f"  Faltam              : {fmt_int(remaining)}")
    lines.append("")
    lines.append("  --- por status ---")
    lines.append(f"    ok              : {fmt_int(ok)}")
    lines.append(f"    empty (texto vazio): {fmt_int(empty)}")
    lines.append(f"    error           : {fmt_int(error)}")
    if pending:
        lines.append(f"    pending         : {fmt_int(pending)}")
    lines.append("")

    by_platform = stats.get("by_platform") or []
    if by_platform:
        lines.append("  --- por rede social (processados) ---")
        for plat, n in by_platform:
            lines.append(f"    {str(plat):<16}: {fmt_int(n)}")
        lines.append("")

    lines.append("  --- velocidade ---")
    if rate_r:
        lines.append(f"    Taxa recente    : {rate_r:8.2f} reg/s")
    else:
        lines.append("    Taxa recente    : — (sem dados suficientes)")
    if rate_o:
        lines.append(f"    Taxa média      : {rate_o:8.2f} reg/s")
    lines.append(f"    Última gravação : {humanize_ago(stats.get('last_row_at'))}")
    lines.append("")
    lines.append("  --- estimativa ---")
    if remaining == 0:
        lines.append("    ✓ CONCLUÍDO — nada pendente")
    elif eta is None:
        lines.append("    ETA             : — (aguardando dados de velocidade)")
    else:
        fim = datetime.now() + timedelta(seconds=eta)
        lines.append(f"    Tempo restante  : {fmt_duration(eta)}")
        lines.append(f"    Conclusão aprox.: {fim.strftime('%d/%m/%Y %H:%M:%S')}")
    lines.append("")
    lines.append(f"  Estado: {'▶ EM EXECUÇÃO' if stats.get('running') else '⏸ PARADO / ocioso'}")
    lines.append(f"  Atualizado em: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
    lines.append("=" * 64)
    return "\n".join(lines)


def one_shot(scope: str = "auto") -> dict:
    with db.get_connection() as conn:
        stats = collect_stats(conn, scope)
    return stats


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Progresso + ETA da análise BERT.")
    p.add_argument("--watch", action="store_true", help="Atualiza continuamente.")
    p.add_argument("--interval", type=float, default=5.0, help="Segundos entre atualizações.")
    p.add_argument("--scope", choices=["auto", "balanced", "rest", "all"], default="auto",
                   help="Contra qual conjunto medir (auto detecta a etapa atual).")
    args = p.parse_args(argv)

    try:
        if not args.watch:
            print(render(one_shot(args.scope)))
            return 0

        while True:
            stats = one_shot(args.scope)
            if sys.stdout.isatty():
                os.system("cls" if os.name == "nt" else "clear")
            print(render(stats))
            if stats["remaining"] == 0:
                print("\n✓ Análise concluída. Encerrando monitor.")
                return 0
            time.sleep(max(1.0, args.interval))
    except KeyboardInterrupt:
        print("\nMonitor encerrado.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
