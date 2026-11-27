"""Executa inferência C3 guardada a partir do artefato treinado v15."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from final_train_runner import C3_LABELS, blocked_path, operational_decision, ordinal_probabilities


def run(args: argparse.Namespace) -> None:
    try:
        import torch
        import torch.nn as nn
        from transformers import AutoConfig, AutoModel, AutoTokenizer
    except ImportError as error:
        raise RuntimeError("Instale requirements.txt antes da inferência") from error
    for path in (args.model_dir.resolve(), args.input.resolve(), args.output.resolve()):
        if blocked_path(path):
            raise ValueError(f"Caminho bloqueado pela proteção do teste: {path}")
    config = json.loads((args.model_dir / "automation_config.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(args.model_dir / "model.pt", map_location="cpu", weights_only=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir / "tokenizer", use_fast=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            encoder_config = AutoConfig.from_pretrained(args.model_dir / "encoder_config")
            self.encoder = AutoModel.from_config(encoder_config)
            self.dropout = nn.Dropout(float(config["dropout"]))
            self.head = nn.Linear(int(self.encoder.config.hidden_size), 4)
        def forward(self, **values):
            hidden = self.dropout(self.encoder(**values).last_hidden_state[:, 0])
            return self.head(hidden)

    model = Model().to(device=device, dtype=torch.float32)
    model.load_state_dict(checkpoint["state_dict"]); model.eval()
    rows = []
    with args.input.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                if not str(item.get("text_redacted", "")).strip():
                    raise ValueError(f"text_redacted ausente em {item.get('record_id')}")
                rows.append(item)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as handle, torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            tokens = tokenizer([item["text_redacted"] for item in batch], padding=True, truncation=True, max_length=config["maximum_tokens"], return_tensors="pt")
            logits = model(**{key: value.to(device) for key, value in tokens.items()}).float().cpu().tolist()
            for item, raw in zip(batch, logits):
                probabilities = ordinal_probabilities(raw, float(config["temperature"]))
                confidence = max(probabilities); label = C3_LABELS[max(range(5), key=lambda index: probabilities[index])]
                if confidence < float(config["confidence_threshold"]): label = "ABSTAIN"
                decision, reason = operational_decision(label, confidence, float(config["confidence_threshold"]))
                result = {
                    "record_id": item.get("record_id"),
                    "predicted_layer3": label,
                    "layer3_probabilities": dict(zip(C3_LABELS, probabilities)),
                    "layer3_confidence": confidence,
                    "operational_decision": decision,
                    "decision_reason": reason,
                    "protocol_id": config["protocol_id"],
                }
                handle.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps({"saved": str(args.output), "records": len(rows), "test_accessed": False}, ensure_ascii=False, indent=2))


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("--model-dir", type=Path, required=True)
    root.add_argument("--input", type=Path, required=True)
    root.add_argument("--output", type=Path, required=True)
    root.add_argument("--batch-size", type=int, default=16)
    return root


if __name__ == "__main__":
    run(parser().parse_args())
