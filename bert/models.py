"""Carregamento dos artefatos congelados e execução da inferência.

Nada do pipeline de inferência é reimplementado: tokenizer, modelo,
Policy B (255+255), Temperature Scaling, thresholds e agregação do
ensemble estão encapsulados no `classify()` de cada repositório,
carregado com `trust_remote_code=True`.
"""
from __future__ import annotations

import logging
from typing import List, Optional

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

log = logging.getLogger("radar.models")


def resolve_device(pref: str) -> str:
    if pref == "cuda":
        if not torch.cuda.is_available():
            log.warning("DEVICE=cuda pedido mas CUDA indisponível; caindo para CPU.")
            return "cpu"
        return "cuda"
    if pref == "cpu":
        return "cpu"
    # auto
    return "cuda" if torch.cuda.is_available() else "cpu"


class EnsembleClassifier:
    """Wrapper fino em torno de um ensemble `radarodio_ensemble` publicado."""

    def __init__(
        self,
        repo: str,
        revision: Optional[str],
        token: Optional[str],
        device: str,
        name: str,
        autocast_bf16: bool = False,
    ) -> None:
        self.repo = repo
        self.revision = revision
        self.name = name
        self.autocast_bf16 = bool(autocast_bf16)

        log.info(
            "[%s] carregando tokenizer de %s@%s",
            name,
            repo,
            (revision or "main")[:12],
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            repo,
            revision=revision,
            token=token,
        )

        log.info("[%s] carregando modelo (trust_remote_code=True)...", name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            repo,
            revision=revision,
            token=token,
            trust_remote_code=True,
        )
        self.model.eval()
        self.model.to(device)
        self.device = device
        self.default_batch_size = 32

        cfg = self.model.config
        log.info(
            "[%s] pronto. task_type=%s ensemble_size=%s labels=%s",
            name,
            getattr(cfg, "task_type", "?"),
            getattr(cfg, "ensemble_size", "?"),
            getattr(cfg, "labels", "?"),
        )

    def classify(self, texts, batch_size: Optional[int] = None):
        """Chama o `classify()` OFICIAL do repositório.

        Aceita uma string (retorna dict) ou uma lista (retorna lista de dicts).
        `torch.inference_mode()` é aplicado por fora (o método oficial já usa
        `torch.no_grad()`); não altera nenhum resultado, apenas evita
        autograd bookkeeping.
        """
        bs = int(batch_size or self.default_batch_size)
        with torch.inference_mode():
            if self.autocast_bf16 and self.device == "cpu":
                with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                    return self.model.classify(
                        texts, tokenizer=self.tokenizer, batch_size=bs
                    )
            return self.model.classify(
                texts, tokenizer=self.tokenizer, batch_size=bs
            )

    # Retrocompatível com exemplos da model card
    def __call__(self, texts, batch_size: Optional[int] = None):
        return self.classify(texts, batch_size=batch_size)
