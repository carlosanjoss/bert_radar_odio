"""Configuração central da aplicação (ambiente + defaults seguros)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv é opcional
    pass


# --- Repositórios congelados de produção --------------------------------
# Revisões (commit SHAs) pinadas para garantir reprodutibilidade exata do
# artefato usado na v0.1. Podem ser sobrescritas por variável de ambiente.
BINARY_REPO_DEFAULT = "Thraaxxxx/radarodio-v01-binary-ensemble"
BINARY_REVISION_DEFAULT = "effc47b2cb4f86f7ccd3803e8ba6cbbe1404140b"

MULTILABEL_REPO_DEFAULT = "Thraaxxxx/radarodio-v01-multilabel-ensemble"
MULTILABEL_REVISION_DEFAULT = "d94f9ce878e8fa12576c290c25e0ec01a9634601"

# Ordem canônica das 10 categorias (idêntica ao label2id do config.json
# do modelo multilabel). NÃO reordenar.
CATEGORIES: List[str] = [
    "ageism",
    "aporophobia",
    "body_shame",
    "capacitism",
    "lgbtphobia",
    "political",
    "racism",
    "religious_intolerance",
    "sexism",
    "xenophobia",
]


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


@dataclass
class Settings:
    # --- Banco de dados -------------------------------------------------
    # OBS: o banco `social_data_pipeline` não existe neste servidor; a tabela
    # `periodo_eleicoes_1_turno` vive em `radar_odio`. O nome do banco é
    # totalmente configurável via DATABASE_URL.
    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql://radar:CHANGE_ME@localhost:5433/radar_odio",
    )
    source_table: str = os.getenv("SOURCE_TABLE", "periodo_eleicoes_1_turno")
    output_table: str = os.getenv("OUTPUT_TABLE", "periodo_eleicoes_1_turno_bert")
    text_column: str = os.getenv("TEXT_COLUMN", "text_normalized")
    id_column: str = os.getenv("ID_COLUMN", "id")

    # Texto original também é copiado para manter rastreabilidade completa.
    store_input_text: bool = _env_bool("STORE_INPUT_TEXT", True)

    # --- Modelos --------------------------------------------------------
    binary_repo: str = os.getenv("BINARY_REPO", BINARY_REPO_DEFAULT)
    binary_revision: Optional[str] = (
        os.getenv("BINARY_REVISION", BINARY_REVISION_DEFAULT) or None
    )
    multilabel_repo: str = os.getenv("MULTILABEL_REPO", MULTILABEL_REPO_DEFAULT)
    multilabel_revision: Optional[str] = (
        os.getenv("MULTILABEL_REVISION", MULTILABEL_REVISION_DEFAULT) or None
    )
    hf_token: Optional[str] = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or None

    # --- Execução -------------------------------------------------------
    fetch_batch_size: int = int(os.getenv("DB_FETCH_BATCH", "2000"))
    model_batch_size: int = int(os.getenv("MODEL_BATCH_SIZE", "32"))
    device: str = os.getenv("DEVICE", "auto")  # auto | cuda | cpu
    max_rows: Optional[int] = (
        int(os.getenv("MAX_ROWS")) if os.getenv("MAX_ROWS") else None
    )

    # --- Otimizações de inferência (não alteram os resultados) ----------
    # Nº de threads do torch. Default = núcleos lógicos (medido como o melhor
    # ponto com bf16 nesta máquina: 24 threads físicas+lógicas).
    torch_threads: int = int(os.getenv("TORCH_THREADS") or (os.cpu_count() or 12))
    # Agrupa textos de comprimento parecido no mesmo lote -> menos padding.
    # (padding é mascarado, então a saída é idêntica).
    length_bucketing: bool = _env_bool("LENGTH_BUCKETING", True)
    # bf16 autocast na CPU (AVX512-BF16). MELHOR CONFIGURAÇÃO (2,1x), mas
    # NÃO é bit-idêntico: use AUTOCAST_BF16=false para reprodutibilidade exata.
    autocast_bf16: bool = _env_bool("AUTOCAST_BF16", True)

    # --- Balanceamento por rede social ----------------------------------
    # Processa quantidades equivalentes de registros por `platform`.
    balance_by_platform: bool = _env_bool("BALANCE_BY_PLATFORM", True)
    # Registros por plataforma. None/vazio = automático (o menor grupo), o que
    # deixa todas as redes com a mesma quantidade sem descartar nenhuma.
    balance_per_platform: Optional[int] = (
        int(os.getenv("BALANCE_PER_PLATFORM"))
        if os.getenv("BALANCE_PER_PLATFORM")
        else None
    )
    # Semente da amostragem determinística (permite reproduzir a mesma seleção).
    balance_seed: str = os.getenv("BALANCE_SEED", "radar-odio-v0.1")

    # Escopo do processamento:
    #   "balanced" = apenas a seleção balanceada (padrão)
    #   "rest"     = apenas o RESTANTE (complemento da seleção balanceada)
    #   "all"      = base inteira, ignorando a seleção
    scope: str = os.getenv("SCOPE", "balanced")

    @property
    def effective_scope(self) -> str:
        if self.scope == "balanced" and not self.balance_by_platform:
            return "all"
        return self.scope

    # Retomar também reprocessa registros cujo status anterior não foi 'ok'.
    retry_errors: bool = _env_bool("RETRY_ERRORS", False)

    categories: List[str] = field(default_factory=lambda: list(CATEGORIES))

    @property
    def worklist_table(self) -> str:
        """Tabela auxiliar com a seleção balanceada de ids a processar."""
        return os.getenv("WORKLIST_TABLE") or f"{self.output_table}_worklist"

    @property
    def platform_column(self) -> str:
        return os.getenv("PLATFORM_COLUMN", "platform")

    @property
    def analysis_table(self) -> str:
        """Tabela dedicada de análise (BERT sobre tudo + hierarquia resolvida)."""
        return os.getenv("ANALYSIS_TABLE") or "analise_bert"

    @property
    def kind_column(self) -> str:
        return os.getenv("KIND_COLUMN", "kind")

    @property
    def external_id_column(self) -> str:
        return os.getenv("EXTERNAL_ID_COLUMN", "external_id")

    @property
    def post_external_id_column(self) -> str:
        return os.getenv("POST_EXTERNAL_ID_COLUMN", "post_external_id")

    @property
    def parent_external_id_column(self) -> str:
        return os.getenv("PARENT_EXTERNAL_ID_COLUMN", "parent_external_id")


settings = Settings()
