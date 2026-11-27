"""CLI independente para as Camadas 3 e 4 do NLI."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import db
from config import ROOT, load_layer_config, settings
from models import Layer3Model, Layer4Model
from normalization import normalize_document
from pipeline import run_layer3, run_layer4


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate() -> None:
    artifact = ROOT / "artifacts" / "camada3"
    manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
    expected = {item["file"]: item["sha256"] for item in manifest["outputs"]}
    checked = {}
    for name in ("model.pt", "automation_config.json", "tokenizer/tokenizer.json", "encoder_config/config.json"):
        digest = sha256(artifact / name)
        if digest != expected[name]:
            raise RuntimeError(f"Hash divergente no artefato C3: {name}")
        checked[name] = digest
    bert_normalizer = ROOT.parent / "bert" / "normalization.py"
    if sha256(ROOT / "normalization.py") != sha256(bert_normalizer):
        raise RuntimeError("A normalizacao NLI divergiu da normalizacao BERT")
    c4 = load_layer_config(4)
    hypotheses = json.loads((ROOT / c4["hypotheses"]).read_text(encoding="utf-8"))
    labels = [item["label"] for item in hypotheses["layer4"]["dimensions"]]
    if labels != c4["labels"]:
        raise RuntimeError("Rotulos C4 divergem das hipoteses congeladas")
    print(json.dumps({"valid": True, "normalization_identical": True, "layer3_artifacts": checked, "layer4_labels": labels, "database_not_accessed": True}, ensure_ascii=False, indent=2))


def schema() -> None:
    with db.connect() as conn:
        source = db.validate_source(conn)
        db.ensure_schema(conn)
    print(json.dumps({"schema_ready": True, **source, "output_table": settings.output_table}, ensure_ascii=False, indent=2))


def smoke(layer: int) -> None:
    texts = [
        normalize_document("Esse grupo e inferior e incapaz."),
        normalize_document("Estao citando uma ofensa para condena-la, nao para apoia-la."),
    ]
    if layer == 3:
        cfg = load_layer_config(3)
        output = Layer3Model(ROOT / cfg["artifact_dir"], settings.device).predict(texts, 2)
    else:
        cfg = load_layer_config(4)
        output = Layer4Model(cfg, settings.device, settings.hf_token).predict(texts, settings.c4_pair_batch_size)
    print(json.dumps(output, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate")
    commands.add_parser("inspect")
    commands.add_parser("schema")
    commands.add_parser("smoke-c3")
    commands.add_parser("smoke-c4")
    for name in ("run-c3", "run-c4", "run-all"):
        command = commands.add_parser(name)
        command.add_argument("--limit", type=int)
    commands.add_parser("progress")
    args = parser.parse_args()

    if args.command == "validate":
        validate()
    elif args.command == "inspect":
        with db.connect() as conn:
            print(json.dumps(db.validate_source(conn), ensure_ascii=False, indent=2))
    elif args.command == "schema":
        schema()
    elif args.command == "smoke-c3":
        smoke(3)
    elif args.command == "smoke-c4":
        smoke(4)
    elif args.command == "run-c3":
        print(json.dumps({"layer3_processed": run_layer3(args.limit)}))
    elif args.command == "run-c4":
        print(json.dumps({"layer4_processed": run_layer4(args.limit)}))
    elif args.command == "run-all":
        print(json.dumps({"layer3_processed": run_layer3(args.limit), "layer4_processed": run_layer4(args.limit)}))
    else:
        with db.connect() as conn:
            print(json.dumps(db.progress(conn), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
