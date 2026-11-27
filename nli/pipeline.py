"""Execucao incremental das duas camadas NLI."""

from __future__ import annotations

import hashlib
from pathlib import Path

from tqdm import tqdm

import db
from config import ROOT, load_layer_config, settings
from models import Layer3Model, Layer4Model


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_layer3(limit: int | None = None) -> int:
    config = load_layer_config(3)
    model = Layer3Model(ROOT / config["artifact_dir"], settings.device)
    processed, after_id = 0, -1
    with db.connect() as conn:
        db.ensure_schema(conn)
        pending = db.pending_count(conn, 3)
        total = min(pending, limit) if limit is not None else pending
        with tqdm(desc="NLI Camada 3", unit="reg", total=total, dynamic_ncols=True) as bar:
            while limit is None or processed < limit:
                size = min(settings.fetch_batch, limit - processed) if limit is not None else settings.fetch_batch
                batch = db.fetch_pending(conn, 3, after_id, size)
                if not batch:
                    break
                after_id = batch[-1][0]
                valid = [(identifier, text) for identifier, text in batch if text.strip()]
                predictions = model.predict([text for _, text in valid], settings.c3_batch_size) if valid else []
                by_id = {identifier: prediction for (identifier, _), prediction in zip(valid, predictions)}
                output = []
                for identifier, text in batch:
                    if not text.strip():
                        output.append({"source_id": identifier, "text_sha256": text_hash(text), "label": None, "confidence": None, "probabilities": None, "decision": "PENDING", "protocol": config["protocol_id"], "status": "empty", "error": None})
                    else:
                        item = by_id[identifier]
                        output.append({"source_id": identifier, "text_sha256": text_hash(text), "label": item["label"], "confidence": item["confidence"], "probabilities": item["probabilities"], "decision": item["decision"], "protocol": item["protocol_id"], "status": "ok", "error": None})
                db.save_c3(conn, output)
                processed += len(batch)
                bar.update(len(batch))
    return processed


def run_layer4(limit: int | None = None) -> int:
    config = load_layer_config(4)
    print("NLI Camada 4: carregando modelo e hipóteses...", flush=True)
    model = Layer4Model(config, settings.device, settings.hf_token)
    processed, after_id = 0, -1
    # Mensagens encaminhadas são frequentes nas fontes eleitorais. Para texto
    # normalizado exatamente igual, as entradas NLI também são exatamente
    # iguais; inferimos uma vez e reaplicamos o mesmo resultado às cópias.
    # Isso reduz somente computação, nunca altera hipótese, limiar ou rótulo.
    prediction_cache: dict[str, dict] = {}
    unique_inferences = 0
    with db.connect() as conn:
        db.ensure_schema(conn)
        pending = db.pending_count(conn, 4)
        total = min(pending, limit) if limit is not None else pending
        # A C4 e muito mais lenta que a C3. Persistir a cada 16 registros
        # torna a barra/ETA observavel e limita a perda em uma interrupcao.
        checkpoint_batch = min(settings.fetch_batch, max(1, settings.c4_pair_batch_size))
        print(
            f"NLI Camada 4: {total:,} pendentes; gravando progresso a cada {checkpoint_batch} registros.",
            flush=True,
        )
        with tqdm(desc="NLI Camada 4", unit="reg", total=total, dynamic_ncols=True) as bar:
            while limit is None or processed < limit:
                size = min(checkpoint_batch, limit - processed) if limit is not None else checkpoint_batch
                batch = db.fetch_pending(conn, 4, after_id, size)
                if not batch:
                    break
                after_id = batch[-1][0]
                valid = [(identifier, text) for identifier, text in batch if text.strip()]
                unseen = list(dict.fromkeys(text for _, text in valid if text not in prediction_cache))
                if unseen:
                    predictions = model.predict(unseen, settings.c4_pair_batch_size)
                    prediction_cache.update(dict(zip(unseen, predictions)))
                    unique_inferences += len(unseen)
                by_id = {identifier: prediction_cache[text] for identifier, text in valid}
                output = []
                for identifier, text in batch:
                    if not text.strip():
                        output.append({"source_id": identifier, "text_sha256": text_hash(text), "labels": [], "details": None, "decision": "PENDING", "hypothesis_set": config["hypothesis_set_id"], "model_revision": config["revision"], "status": "empty", "error": None})
                    else:
                        item = by_id[identifier]
                        output.append({"source_id": identifier, "text_sha256": text_hash(text), "labels": item["labels"], "details": item["details"], "decision": item["decision"], "hypothesis_set": item["hypothesis_set_id"], "model_revision": item["model_revision"], "status": "ok", "error": None})
                db.save_c4(conn, output)
                processed += len(batch)
                bar.update(len(batch))
                bar.set_postfix(unique=unique_inferences, cache=len(prediction_cache))
        print(
            f"NLI Camada 4: {processed:,} registros gravados; "
            f"{unique_inferences:,} textos distintos inferidos nesta execução.",
            flush=True,
        )
    return processed
