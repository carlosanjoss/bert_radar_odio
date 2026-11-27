"""Treina o artefato C3 ordinal v15 sem acessar qualquer conjunto de teste."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

C3_LABELS = ("N1", "N2", "N3", "N4", "N5")
PROTOCOL_ID = "nli-c3-automation-macrof1-v15"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def blocked_path(path: Path) -> bool:
    lowered = str(path).lower()
    return "test" in lowered or "frozen" in lowered


def verify_manifest(protocol_path: Path) -> None:
    manifest = protocol_path.parent / "MANIFEST.sha256"
    if not manifest.exists():
        raise ValueError("MANIFEST.sha256 do protocolo ausente")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, filename = line.split("  ", 1)
        candidate = protocol_path.parent / filename
        if not candidate.exists() or sha256_file(candidate) != expected:
            raise ValueError(f"Manifesto inválido para {filename}")


def load_base(protocol: dict[str, Any], protocol_path: Path):
    relative, expected = next(iter(protocol["implementation_dependencies"].items()))
    roots = [protocol_path.parents[1], Path.cwd(), Path(__file__).resolve().parents[2]]
    candidates = [root / relative for root in roots]
    path = next((item for item in candidates if item.exists()), None)
    if path is None:
        raise FileNotFoundError(f"Dependência não encontrada: {relative}")
    if sha256_file(path) != expected:
        raise ValueError("Hash da dependência-base divergente")
    specification = importlib.util.spec_from_file_location("nli_v15_base", path)
    module = importlib.util.module_from_spec(specification)
    assert specification and specification.loader
    specification.loader.exec_module(module)
    return module


def ordinal_probabilities(logits: list[float], temperature: float = 1.0) -> list[float]:
    if temperature <= 0:
        raise ValueError("temperature deve ser positiva")
    cumulative = []
    for value in logits:
        scaled = value / temperature
        probability = 1 / (1 + math.exp(-scaled)) if scaled >= 0 else math.exp(scaled) / (1 + math.exp(scaled))
        cumulative.append(probability)
    for index in range(1, len(cumulative)):
        cumulative[index] = min(cumulative[index], cumulative[index - 1])
    probabilities = [1 - cumulative[0]]
    probabilities.extend(cumulative[index - 1] - cumulative[index] for index in range(1, 4))
    probabilities.append(cumulative[-1])
    total = sum(max(0.0, value) for value in probabilities) or 1.0
    return [max(0.0, value) / total for value in probabilities]


def operational_decision(label: str, confidence: float, threshold: float = 0.35) -> tuple[str, str]:
    if label == "ABSTAIN" or confidence < threshold:
        return "REVIEW", "low_confidence_or_abstention"
    if label in {"N4", "N5"}:
        return "REVIEW", "rare_class"
    if label in {"N1", "N2", "N3"}:
        return "AUTO", "accepted_common_class"
    return "REVIEW", "unknown_label"


def validate_inputs(protocol_path: Path, split_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]], Any]:
    for path in (protocol_path, split_dir):
        if blocked_path(path.resolve()):
            raise ValueError(f"Caminho bloqueado pela proteção do teste: {path}")
    protocol = load_json(protocol_path)
    if protocol.get("protocol_id") != PROTOCOL_ID:
        raise ValueError("Protocolo inesperado")
    verify_manifest(protocol_path)
    base = load_base(protocol, protocol_path)
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for split in ("development", "validation"):
        path = split_dir / f"{split}.jsonl"
        expected_hash = protocol["source_gold_sha256"][path.name]
        if sha256_file(path) != expected_hash:
            raise ValueError(f"Hash divergente em {path.name}")
        selected = load_jsonl(path)
        if len(selected) != protocol["records_by_split"][split]:
            raise ValueError(f"Contagem divergente em {split}")
        for row in selected:
            if row.get("split") != split or row.get("layer3_level") not in C3_LABELS:
                raise ValueError(f"Registro inválido: {row.get('record_id')}")
            if not str(row.get("text_redacted", "")).strip():
                raise ValueError(f"Texto vazio: {row.get('record_id')}")
            if row.get("record_id") in seen_ids:
                raise ValueError(f"record_id duplicado: {row.get('record_id')}")
            seen_ids.add(row["record_id"])
        rows.extend(selected)
    if len(rows) != protocol["records_expected"]:
        raise ValueError("Total de registros divergente")
    if Counter(row["layer3_level"] for row in rows) != Counter(protocol["class_support"]):
        raise ValueError("Suporte das classes divergente")
    if len(set(base.leakage_group_ids(rows))) != protocol["leakage_components_expected"]:
        raise ValueError("Componentes de vazamento divergentes")
    return protocol, rows, base


def validate_command(args: argparse.Namespace) -> None:
    protocol, rows, base = validate_inputs(args.protocol.resolve(), args.split_dir.resolve())
    print(json.dumps({
        "valid": True,
        "protocol_id": protocol["protocol_id"],
        "records": len(rows),
        "components": len(set(base.leakage_group_ids(rows))),
        "class_support": dict(Counter(row["layer3_level"] for row in rows)),
        "test_accessed": False,
    }, ensure_ascii=False, indent=2))


def train_command(args: argparse.Namespace) -> None:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as functional
        from huggingface_hub import model_info
        from torch.utils.data import DataLoader, Dataset
        from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
    except ImportError as error:
        raise RuntimeError("Instale requirements.txt antes do treinamento") from error

    protocol_path = args.protocol.resolve()
    split_dir = args.split_dir.resolve()
    output_dir = args.output_dir.resolve()
    if blocked_path(output_dir):
        raise ValueError("Diretório de saída bloqueado pela proteção do teste")
    protocol, all_rows, _ = validate_inputs(protocol_path, split_dir)
    training = protocol["final_training"]
    selected = list(range(min(args.smoke_records, len(all_rows)))) if args.smoke else list(range(len(all_rows)))
    rows = [all_rows[index] for index in selected]
    seed = int(training["seed"])
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not (args.smoke and args.allow_cpu):
        raise RuntimeError("Treinamento completo requer CUDA; --allow-cpu só vale com --smoke")
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    scaler_enabled = device.type == "cuda" and amp_dtype == torch.float16

    config = protocol["selected_configuration"]
    model_id = config["backbone"]
    revision = model_info(model_id, revision=config["revision"]).sha
    if not revision:
        raise RuntimeError("Não foi possível resolver a revisão do backbone")
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, use_fast=False)

    class Data(Dataset):
        def __len__(self): return len(rows)
        def __getitem__(self, index):
            level = C3_LABELS.index(rows[index]["layer3_level"])
            return rows[index]["text_redacted"], level

    def collate(items):
        tokens = tokenizer([item[0] for item in items], padding=True, truncation=True, max_length=config["maximum_tokens"], return_tensors="pt")
        tokens["labels"] = torch.tensor([item[1] for item in items], dtype=torch.long)
        return tokens

    class OrdinalModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(model_id, revision=revision, use_safetensors=True)
            if training.get("gradient_checkpointing"):
                self.encoder.gradient_checkpointing_enable()
            self.dropout = nn.Dropout(float(config["dropout"]))
            self.head = nn.Linear(int(self.encoder.config.hidden_size), 4)

        def forward(self, input_ids, attention_mask, token_type_ids=None):
            values = {"input_ids": input_ids, "attention_mask": attention_mask}
            if token_type_ids is not None: values["token_type_ids"] = token_type_ids
            hidden = self.dropout(self.encoder(**values).last_hidden_state[:, 0])
            return self.head(hidden)

    counts = Counter(row["layer3_level"] for row in rows)
    weights = []
    for boundary in range(4):
        positives = sum(counts[label] for label in C3_LABELS[boundary + 1:])
        negatives = len(rows) - positives
        weights.append(min(float(config["maximum_positive_weight"]), negatives / max(1, positives)))
    pos_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    model = OrdinalModel().to(device=device, dtype=torch.float32)
    loader_generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(Data(), batch_size=args.batch_size, shuffle=True, collate_fn=collate, generator=loader_generator)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(training["learning_rate"]), weight_decay=float(training["weight_decay"]))
    epochs = 1 if args.smoke else int(training["epochs"])
    accumulation = 1 if args.smoke else int(training["gradient_accumulation_steps"])
    updates = math.ceil(len(loader) / accumulation) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(updates * float(training["warmup_ratio"])), updates)
    scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    losses = []
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train(); optimizer.zero_grad(set_to_none=True); epoch_loss = 0.0
        for step, batch in enumerate(loader, 1):
            labels = batch.pop("labels").to(device)
            targets = torch.stack([(labels > boundary).float() for boundary in range(4)], dim=1)
            inputs = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = model(**inputs)
                raw_loss = functional.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weights)
                loss = raw_loss / accumulation
            scaler.scale(loss).backward(); epoch_loss += float(raw_loss.detach().cpu())
            if step % accumulation == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(training["maximum_gradient_norm"]))
                scaler.step(optimizer); scaler.update(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
        mean_loss = epoch_loss / max(1, len(loader)); losses.append(mean_loss)
        print(f"epoch={epoch}/{epochs} training_loss={mean_loss:.6f}", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "resolved_revision": revision, "protocol_id": PROTOCOL_ID}, output_dir / "model.pt")
    tokenizer.save_pretrained(output_dir / "tokenizer")
    model.encoder.config.save_pretrained(output_dir / "encoder_config")
    automation_config = {
        "protocol_id": PROTOCOL_ID,
        "status": "guarded_automation_requires_new_frozen_test",
        "architecture": config["architecture"],
        "backbone": model_id,
        "resolved_revision": revision,
        "labels": list(C3_LABELS),
        "maximum_tokens": config["maximum_tokens"],
        "dropout": config["dropout"],
        "temperature": config["temperature"],
        "confidence_threshold": config["confidence_threshold"],
        "operational_policy": protocol["operational_policy"],
        "test_accessed": False,
    }
    (output_dir / "automation_config.json").write_text(json.dumps(automation_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {
        "protocol_id": PROTOCOL_ID,
        "smoke": args.smoke,
        "records": len(rows),
        "epochs": epochs,
        "training_loss_by_epoch": losses,
        "metrics": "not_computed_final_generalization_requires_new_frozen_test",
        "test_accessed": False,
        "runtime_seconds": round(time.time() - started, 3),
    }
    (output_dir / "training_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    source_dir = Path(__file__).resolve().parent
    for name in ("final_train_runner.py", "automation_infer.py", "requirements.txt"):
        shutil.copy2(source_dir / name, output_dir / name)
    outputs = sorted(
        path.relative_to(output_dir).as_posix()
        for path in output_dir.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    )
    manifest = {
        "protocol_sha256": sha256_file(protocol_path),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "inputs": [{"file": name, "sha256": sha256_file(split_dir / name)} for name in ("development.jsonl", "validation.jsonl")],
        "outputs": [{"file": name, "sha256": sha256_file(output_dir / Path(name))} for name in outputs],
        "test_accessed": False,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"saved": str(output_dir), "status": automation_config["status"], "test_accessed": False}, ensure_ascii=False, indent=2))


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate")
    validate.add_argument("--split-dir", type=Path, required=True)
    validate.add_argument("--protocol", type=Path, required=True)
    validate.set_defaults(func=validate_command)
    train = commands.add_parser("train")
    train.add_argument("--split-dir", type=Path, required=True)
    train.add_argument("--protocol", type=Path, required=True)
    train.add_argument("--output-dir", type=Path, required=True)
    train.add_argument("--batch-size", type=int, default=8)
    train.add_argument("--smoke", action="store_true")
    train.add_argument("--smoke-records", type=int, default=100)
    train.add_argument("--allow-cpu", action="store_true")
    train.set_defaults(func=train_command)
    return root


if __name__ == "__main__":
    arguments = parser().parse_args()
    arguments.func(arguments)
