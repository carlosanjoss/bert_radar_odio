"""Configuracao isolada do pipeline NLI."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).with_name(".env"))
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    return default if value is None else value.strip().lower() in {"1", "true", "yes", "on"}


def safe_identifier(value: str, name: str) -> str:
    if not IDENTIFIER.fullmatch(value):
        raise ValueError(f"Identificador SQL invalido em {name}: {value!r}")
    return value


def load_layer_config(layer: int) -> dict:
    path = ROOT / "config" / f"camada{layer}.json"
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Settings:
    database_url: str = os.getenv("DATABASE_URL", "postgresql://radar:CHANGE_ME@localhost:5433/radar_odio")
    source_table: str = safe_identifier(os.getenv("NLI_SOURCE_TABLE", "analise_bert_full"), "NLI_SOURCE_TABLE")
    output_table: str = safe_identifier(os.getenv("NLI_OUTPUT_TABLE", "analise_nli"), "NLI_OUTPUT_TABLE")
    source_id_column: str = safe_identifier(os.getenv("NLI_SOURCE_ID_COLUMN", "original_id"), "NLI_SOURCE_ID_COLUMN")
    text_column: str = safe_identifier(os.getenv("NLI_TEXT_COLUMN", "text_normalized"), "NLI_TEXT_COLUMN")
    source_filter: str = os.getenv("NLI_SOURCE_FILTER", "status = 'ok' AND is_hate IS TRUE")
    fetch_batch: int = int(os.getenv("NLI_FETCH_BATCH", "128"))
    c3_batch_size: int = int(os.getenv("NLI_C3_BATCH_SIZE", "8"))
    c4_pair_batch_size: int = int(os.getenv("NLI_C4_PAIR_BATCH_SIZE", "16"))
    device: str = os.getenv("NLI_DEVICE", "auto")
    retry_errors: bool = env_bool("NLI_RETRY_ERRORS", False)
    hf_token: str | None = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or None

    def __post_init__(self) -> None:
        if ";" in self.source_filter or "--" in self.source_filter or "/*" in self.source_filter:
            raise ValueError("NLI_SOURCE_FILTER contem sintaxe SQL proibida")
        if min(self.fetch_batch, self.c3_batch_size, self.c4_pair_batch_size) < 1:
            raise ValueError("Tamanhos de lote devem ser positivos")


settings = Settings()
