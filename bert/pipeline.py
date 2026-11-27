"""Orquestração do pipeline hierárquico binário -> multilabel."""
from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional, Tuple

import psycopg2.extras
import torch
from tqdm import tqdm

import db
from config import settings
from models import EnsembleClassifier, resolve_device

log = logging.getLogger("radar.pipeline")

BINARY_LABEL_HATE = "hate"


def _empty_result(status: str, message: str) -> Dict:
    return {"_status": status, "_error": message}


def _classify_safe(clf: EnsembleClassifier, texts: List[str], bs: int, tag: str) -> List[Dict]:
    """Executa classify em lote; em caso de falha, isola por linha."""
    try:
        return list(clf.classify(texts, batch_size=bs))
    except Exception as exc:  # noqa: BLE001
        log.exception("[%s] falha no lote (n=%d); reprocessando linha a linha", tag, len(texts))
        out: List[Dict] = []
        for t in texts:
            try:
                out.append(clf.classify(t, batch_size=1))
            except Exception as exc2:  # noqa: BLE001
                out.append(_empty_result("error", f"{type(exc2).__name__}: {exc2}"))
        return out


def _classify_ordered(clf: EnsembleClassifier, texts: List[str], bs: int, tag: str) -> List[Dict]:
    """Executa o classify, opcionalmente agrupando textos por comprimento.

    O bucketing reduz o padding (o padding já é mascarado pelo attention_mask
    do modelo oficial), portanto a saída é idêntica — muda apenas a ordem de
    processamento. Os resultados são devolvidos na ordem original.
    """
    if not settings.length_bucketing or len(texts) < 2:
        return _classify_safe(clf, texts, bs, tag)

    # Chave de ordenação: proxy barato do nº de tokens EFETIVOS. O Policy B
    # corta em 510 tokens de conteúdo, então tudo acima disso tem o mesmo
    # custo — usamos um teto em caracteres (~510 tokens) para não distorcer.
    key = lambda i: min(len(texts[i]), 2600)  # noqa: E731
    order = sorted(range(len(texts)), key=key)
    ordered = [texts[i] for i in order]
    res = _classify_safe(clf, ordered, bs, tag)

    out: List[Optional[Dict]] = [None] * len(texts)
    for pos, i in enumerate(order):
        out[i] = res[pos]
    return out  # type: ignore[return-value]


def _bert_values(
    binary_res: Optional[Dict],
    ml_res: Optional[Dict],
    elapsed_ms: int,
    status: str,
    error_message: Optional[str],
) -> List:
    """Monta a lista de valores das colunas derivadas na ordem da DDL."""
    cats = settings.categories

    if binary_res is None:
        binary_part = [None, None, None, None, None, None]
        ml_part = [None] * len(cats) + [None, None]
        base = binary_part + ml_part
        return base + [
            settings.binary_repo,
            settings.binary_revision,
            None,
            None,
            elapsed_ms,
            status,
            error_message,
        ]

    binary_label = binary_res.get("label")
    binary_part = [
        binary_label,
        binary_res.get("score"),
        binary_res.get("hate_probability"),
        binary_res.get("original_content_tokens"),
        binary_res.get("truncated_policy_b"),
        None,  # multilabel_labels
    ]

    ml_part = [None] * len(cats) + [None, None]
    ml_repo = None
    ml_rev = None
    if ml_res is not None:
        scores = ml_res.get("scores", {}) or {}
        ml_part = [scores.get(c) for c in cats] + [
            ml_res.get("original_content_tokens"),
            ml_res.get("truncated_policy_b"),
        ]
        # multilabel_labels já fica em binary_part[5]
        binary_part[5] = ml_res.get("labels")
        ml_repo = settings.multilabel_repo
        ml_rev = settings.multilabel_revision

    return binary_part + ml_part + [
        settings.binary_repo,
        settings.binary_revision,
        ml_repo,
        ml_rev,
        elapsed_ms,
        status,
        error_message,
    ]


def process_batch(
    conn,
    binary_clf: EnsembleClassifier,
    ml_clf_holder: List[Optional[EnsembleClassifier]],
    rows: List[Tuple],
    column_names: List[str],
    pk_col: str,
    insert_sql: str,
    model_batch_size: int,
) -> int:
    """Processa um lote já lido do banco e grava os resultados."""
    mirror_cols = column_names[1:]
    offset = 1 if column_names and column_names[0] == "__seq" else 0
    text_index = column_names.index(settings.text_column)
    t0 = time.perf_counter()

    # 1) Preparar textos válidos
    valid_idx: List[int] = []
    valid_texts: List[str] = []
    for i, row in enumerate(rows):
        raw = row[text_index]
        if raw is None or str(raw).strip() == "":
            continue
        valid_idx.append(i)
        valid_texts.append(str(raw))

    binary_results: List[Optional[Dict]] = [None] * len(rows)
    ml_results: List[Optional[Dict]] = [None] * len(rows)
    statuses: List[str] = ["ok"] * len(rows)
    errors: List[Optional[str]] = [None] * len(rows)

    # marca vazios
    for i, row in enumerate(rows):
        raw = row[text_index]
        if raw is None or str(raw).strip() == "":
            statuses[i] = "empty"
            errors[i] = "text_normalized vazio ou nulo"

    if valid_texts:
        bin_out = _classify_ordered(binary_clf, valid_texts, model_batch_size, "binary")
        for pos, i in enumerate(valid_idx):
            res = bin_out[pos]
            if res.get("_status") == "error":
                statuses[i] = "error"
                errors[i] = res.get("_error")
            else:
                binary_results[i] = res

        # 2) Multilabel apenas para hate
        hate_positions = [
            (pos, valid_idx[pos])
            for pos in range(len(valid_idx))
            if binary_results[valid_idx[pos]] is not None
            and binary_results[valid_idx[pos]].get("label") == BINARY_LABEL_HATE
        ]
        if hate_positions:
            if ml_clf_holder[0] is None:
                log.info("Carregando ensemble multilabel (primeiro resultado 'hate')...")
                ml_clf_holder[0] = EnsembleClassifier(
                    repo=settings.multilabel_repo,
                    revision=settings.multilabel_revision,
                    token=settings.hf_token,
                    device=binary_clf.device,
                    name="multilabel",
                    autocast_bf16=settings.autocast_bf16,
                )
            ml_clf = ml_clf_holder[0]
            ml_texts = [valid_texts[pos] for pos, _ in hate_positions]
            ml_out = _classify_ordered(ml_clf, ml_texts, model_batch_size, "multilabel")
            for k, (_, i) in enumerate(hate_positions):
                res = ml_out[k]
                if res.get("_status") == "error":
                    statuses[i] = "error"
                    errors[i] = f"multilabel: {res.get('_error')}"
                    binary_results[i] = None
                else:
                    ml_results[i] = res

    # 3) Montar valores
    elapsed_ms = int((time.perf_counter() - t0) * 1000 / max(len(rows), 1))
    values: List[Tuple] = []
    for i, row in enumerate(rows):
        original_id = row[offset]
        mirror_values = list(row[offset + 1:])
        vals = _bert_values(
            binary_results[i],
            ml_results[i],
            elapsed_ms,
            statuses[i],
            errors[i],
        )
        values.append(tuple([original_id] + mirror_values + vals))

    # 4) Inserir
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(cur, insert_sql, values, page_size=500)
    conn.commit()
    return len(values)


def run(
    limit: Optional[int] = None,
    max_rows: Optional[int] = None,
    retry_errors: bool = False,
    model_batch_size: Optional[int] = None,
    rebuild_worklist: bool = False,
) -> Dict:
    """Executa o pipeline completo com retomada e commits periódicos."""
    model_batch_size = model_batch_size or settings.model_batch_size
    if settings.torch_threads:
        torch.set_num_threads(settings.torch_threads)
    device = resolve_device(settings.device)
    log.info(
        "Dispositivo=%s | threads=%d | bucketing=%s | bf16=%s",
        device,
        torch.get_num_threads(),
        settings.length_bucketing,
        settings.autocast_bf16,
    )

    scope = settings.effective_scope
    with db.get_connection() as conn:
        db.ensure_schema(conn)
        with conn.cursor() as cur:
            cur.execute(f"SELECT count(*) FROM public.{settings.source_table}")
            source_total = cur.fetchone()[0]

        if scope == "balanced":
            plan = db.ensure_worklist(conn, rebuild=rebuild_worklist)
            total_source = plan.get("selected") or plan["total"]
            log.info("Balanceamento por rede social ATIVO (semente=%r):", settings.balance_seed)
            for plat, n in plan["counts"].items():
                log.info("   disponível  %-12s %10d  -> cota %d", plat, n, plan["quota"])
            log.info(
                "   TOTAL selecionado: %d registros (%d por rede x %d redes)%s",
                total_source,
                plan["quota"],
                plan["platforms"],
                "  [recriado]" if rebuild_worklist else "",
            )
        elif scope == "rest":
            if not db.worklist_exists(conn):
                raise RuntimeError(
                    "Escopo 'rest' exige a seleção balanceada existente. "
                    "Rode o escopo 'balanced' primeiro (main.py run) ou "
                    "main.py balance --rebuild."
                )
            plan = db.ensure_worklist(conn, rebuild=False)
            selected = plan.get("selected", 0)
            total_source = source_total - selected
            log.info(
                "Escopo RESTANTE (complemento da seleção balanceada): %d registros "
                "a processar (%d já cobertos pela seleção de %d redes).",
                total_source,
                selected,
                plan["platforms"],
            )
        else:
            total_source = source_total
            log.info("Escopo ALL (base inteira, sem balanceamento): %d registros.", total_source)

        pk_col, _columns = db.introspect_source(conn)
        remaining = db.count_remaining(conn, pk_col, retry_errors)

    log.info(
        "Origem: %d registros | a processar: %d (retry_errors=%s)",
        total_source,
        remaining,
        retry_errors,
    )

    # Carrega o ensemble binário (sempre necessário)
    binary_clf = EnsembleClassifier(
        repo=settings.binary_repo,
        revision=settings.binary_revision,
        token=settings.hf_token,
        device=device,
        name="binary",
        autocast_bf16=settings.autocast_bf16,
    )
    ml_clf_holder: List[Optional[EnsembleClassifier]] = [None]

    processed = 0
    last_id = -1
    progress_total = remaining if (limit is None or limit >= remaining) else limit
    if max_rows is not None:
        progress_total = min(progress_total, max_rows)

    with db.get_connection() as conn:
        pk_col, columns = db.introspect_source(conn)
        mirror_cols = [c["name"] for c in columns if c["name"] != pk_col]
        on_conflict = "update" if retry_errors else "nothing"
        insert_sql, _ = db.prepare_insert(mirror_cols, on_conflict)

        bar = tqdm(total=progress_total, desc="BERT", unit="reg", dynamic_ncols=True)
        try:
            while True:
                if limit is not None and processed >= limit:
                    break
                if max_rows is not None and processed >= max_rows:
                    break

                batch_limit = settings.fetch_batch_size
                if limit is not None:
                    batch_limit = min(batch_limit, limit - processed)
                if max_rows is not None:
                    batch_limit = min(batch_limit, max_rows - processed)
                if batch_limit <= 0:
                    break

                rows, column_names = db.fetch_batch(
                    conn, pk_col, last_id, batch_limit, retry_errors
                )
                if not rows:
                    break

                n = process_batch(
                    conn,
                    binary_clf,
                    ml_clf_holder,
                    rows,
                    column_names,
                    pk_col,
                    insert_sql,
                    model_batch_size,
                )

                last_id = rows[-1][0]
                processed += n
                bar.update(n)
        except KeyboardInterrupt:
            log.warning("Interrompido pelo usuário após %d registros. Progresso salvo.", processed)
        finally:
            bar.close()

    log.info("Concluído. Registros processados nesta execução: %d", processed)
    return {"processed": processed, "device": device, "remaining_before": remaining}
