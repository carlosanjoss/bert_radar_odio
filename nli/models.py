"""Modelos independentes para as Camadas 3 e 4."""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from config import ROOT

C3_LABELS = ("N1", "N2", "N3", "N4", "N5")


def choose_device(requested: str, torch: Any):
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("NLI_DEVICE=cuda, mas CUDA nao esta disponivel")
    if requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ordinal_probabilities(logits: list[float], temperature: float) -> list[float]:
    cumulative = [1.0 / (1.0 + math.exp(-value / temperature)) for value in logits]
    for index in range(1, len(cumulative)):
        cumulative[index] = min(cumulative[index], cumulative[index - 1])
    probabilities = [1 - cumulative[0]]
    probabilities.extend(cumulative[index - 1] - cumulative[index] for index in range(1, 4))
    probabilities.append(cumulative[-1])
    total = sum(max(0.0, value) for value in probabilities) or 1.0
    return [max(0.0, value) / total for value in probabilities]


class Layer3Model:
    def __init__(self, artifact_dir: Path, device_name: str = "auto") -> None:
        try:
            import torch
            import torch.nn as nn
            from transformers import AutoConfig, AutoModel, AutoTokenizer
        except ImportError as error:
            raise RuntimeError("Instale nli/requirements.txt") from error

        self.torch = torch
        self.device = choose_device(device_name, torch)
        self.config = json.loads((artifact_dir / "automation_config.json").read_text(encoding="utf-8"))
        self.tokenizer = AutoTokenizer.from_pretrained(artifact_dir / "tokenizer", use_fast=False)
        encoder_config = AutoConfig.from_pretrained(artifact_dir / "encoder_config")

        class Model(nn.Module):
            def __init__(self, cfg, dropout: float):
                super().__init__()
                self.encoder = AutoModel.from_config(cfg)
                self.dropout = nn.Dropout(dropout)
                self.head = nn.Linear(int(cfg.hidden_size), 4)

            def forward(self, **values):
                hidden = self.dropout(self.encoder(**values).last_hidden_state[:, 0])
                return self.head(hidden)

        checkpoint = torch.load(artifact_dir / "model.pt", map_location="cpu", weights_only=True)
        self.model = Model(encoder_config, float(self.config["dropout"])).to(self.device, dtype=torch.float32)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

    def predict(self, texts: list[str], batch_size: int) -> list[dict[str, Any]]:
        results = []
        with self.torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                part = texts[start:start + batch_size]
                tokens = self.tokenizer(
                    part, padding=True, truncation=True,
                    max_length=int(self.config["maximum_tokens"]), return_tensors="pt",
                )
                logits = self.model(**{key: value.to(self.device) for key, value in tokens.items()}).float().cpu().tolist()
                for raw in logits:
                    probabilities = ordinal_probabilities(raw, float(self.config["temperature"]))
                    best = max(range(5), key=lambda index: probabilities[index])
                    label, confidence = C3_LABELS[best], probabilities[best]
                    if confidence < float(self.config["confidence_threshold"]):
                        label = "ABSTAIN"
                    auto = label in set(self.config["operational_policy"]["auto_accept_labels"]) and confidence >= float(self.config["confidence_threshold"])
                    results.append({
                        "label": label,
                        "confidence": confidence,
                        "probabilities": dict(zip(C3_LABELS, probabilities)),
                        "decision": "CANDIDATE_AUTO" if auto else "PENDING",
                        "protocol_id": self.config["protocol_id"],
                    })
        return results


def resolve_nli_indices(id2label: dict[Any, Any]) -> dict[str, int]:
    normalized = {int(index): str(label).lower() for index, label in id2label.items()}
    aliases = {"entailment": ("entail",), "neutral": ("neutral",), "contradiction": ("contrad",)}
    result = {}
    for name, candidates in aliases.items():
        matches = [index for index, label in normalized.items() if any(candidate in label for candidate in candidates)]
        if len(matches) != 1:
            raise ValueError(f"Nao foi possivel resolver {name} em id2label={normalized}")
        result[name] = matches[0]
    if len(set(result.values())) != 3:
        raise ValueError(f"Mapeamento NLI invalido: {result}")
    return result


class Layer4Model:
    def __init__(self, config: dict[str, Any], device_name: str = "auto", token: str | None = None) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as error:
            raise RuntimeError("Instale nli/requirements.txt") from error

        self.torch = torch
        self.config = config
        self.device = choose_device(device_name, torch)
        self.hypotheses = json.loads((ROOT / config["hypotheses"]).read_text(encoding="utf-8"))
        options = {"revision": config["revision"], "token": token}
        self.tokenizer = AutoTokenizer.from_pretrained(config["model_id"], **options)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            config["model_id"], use_safetensors=True, **options,
        ).to(self.device)
        self.model.eval()
        self.indices = resolve_nli_indices(self.model.config.id2label)
        self.templates = []
        for dimension in self.hypotheses["layer4"]["dimensions"]:
            selected_positive = dimension["positive"][1]
            for polarity, hypotheses in (
                ("positive", [selected_positive]),
                ("contrastive", dimension["contrastive"]),
                ("neutral_control", [dimension["neutral_control"]]),
            ):
                for hypothesis in hypotheses:
                    self.templates.append((dimension["label"], polarity, hypothesis["text"]))

    def _entailment(self, pairs: list[tuple[str, str]], pair_batch_size: int) -> list[float]:
        scores = []
        with self.torch.inference_mode():
            for start in range(0, len(pairs), pair_batch_size):
                part = pairs[start:start + pair_batch_size]
                tokens = self.tokenizer(
                    [item[0] for item in part], [item[1] for item in part],
                    padding=True, truncation=True, max_length=int(self.config["maximum_tokens"]), return_tensors="pt",
                )
                probabilities = self.torch.softmax(
                    self.model(**{key: value.to(self.device) for key, value in tokens.items()}).logits.float(), dim=-1,
                ).cpu().tolist()
                scores.extend(float(vector[self.indices["entailment"]]) for vector in probabilities)
        return scores

    def predict(self, texts: list[str], pair_batch_size: int) -> list[dict[str, Any]]:
        pairs = [(text, template[2]) for text in texts for template in self.templates]
        scores = self._entailment(pairs, pair_batch_size)
        per_text = len(self.templates)
        outputs = []
        for text_index in range(len(texts)):
            grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
            current = scores[text_index * per_text:(text_index + 1) * per_text]
            for (label, polarity, _), value in zip(self.templates, current):
                grouped[(label, polarity)].append(value)
            labels, details, any_abstention = [], {}, False
            for label in self.config["labels"]:
                positive = max(grouped[(label, "positive")])
                contrastive = max(grouped[(label, "contrastive")])
                neutral = max(grouped[(label, "neutral_control")])
                score = positive - float(self.config["contrastive_penalty"]) * contrastive
                reasons = []
                if abs(score - float(self.config["threshold"])) <= float(self.config["uncertainty_band"]):
                    reasons.append("score_inside_uncertainty_band")
                if statistics.pstdev(grouped[(label, "positive")]) > float(self.config["maximum_paraphrase_std"]):
                    reasons.append("paraphrase_instability")
                if positive >= 0.5 and contrastive >= 0.5:
                    reasons.append("positive_and_contrastive_conflict")
                if neutral > positive and neutral > contrastive:
                    reasons.append("neutral_control_dominates")
                accepted = not reasons
                predicted = accepted and score >= float(self.config["threshold"])
                if predicted:
                    labels.append(label)
                any_abstention = any_abstention or not accepted
                details[label] = {
                    "predicted": predicted, "accepted": accepted, "score": score,
                    "positive": positive, "contrastive": contrastive, "neutral": neutral,
                    "abstention_reasons": reasons,
                }
            outputs.append({
                "labels": labels,
                "details": details,
                "decision": "EXPERIMENTAL_WITH_ABSTENTION" if any_abstention else "EXPERIMENTAL",
                "hypothesis_set_id": self.config["hypothesis_set_id"],
                "model_revision": self.config["revision"],
            })
        return outputs
