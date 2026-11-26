"""Central configuration for Ask-a-Care-Resource.

All hyperparameters, model identifiers, storage paths, and API settings live
here so experiments and threshold calibrations remain reproducible.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime configuration for ingestion, retrieval, and generation."""

    # Paths
    data_dir: Path = BASE_DIR / "data"
    raw_dir: Path = BASE_DIR / "data" / "raw"
    manifest_path: Path = BASE_DIR / "data" / "sources_manifest.json"
    processed_chunks_path: Path = BASE_DIR / "data" / "processed_chunks.jsonl"
    qdrant_local_path: Path = BASE_DIR / "qdrant_db"
    eval_set_path: Path = BASE_DIR / "eval" / "eval_set.json"
    eval_output_dir: Path = BASE_DIR / "eval" / "results"

    # Qdrant Vector Store (Cloud if env vars present, otherwise local disk)
    qdrant_url: str = os.getenv("QDRANT_URL", "").strip()
    qdrant_api_key: str = os.getenv("QDRANT_API_KEY", "").strip()
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "ask_a_care_resource").strip()

    # Embeddings & Chunking
    embedding_model_name: str = "intfloat/multilingual-e5-small"
    embedding_dim: int = 384
    chunk_size_chars: int = 650
    chunk_overlap_chars: int = 120
    min_chunk_chars: int = 60

    # Retrieval & Abstention Gate
    top_k: int = 6
    candidate_pool_k: int = 20
    rrf_k: int = 60
    max_chunks_per_doc: int = 3
    confidence_threshold: float = 0.835  # Empirically calibrated E5 floor; swept in eval/evaluate.py

    # LLM Generation (OpenAI-compatible: Groq default, optional Cerebras)
    llm_provider: str = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    groq_api_key: str = os.getenv("GROQ_API_KEY", "").strip()
    groq_base_url: str = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").strip()
    groq_model: str = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b").strip()

    cerebras_api_key: str = os.getenv("CEREBRAS_API_KEY", "").strip()
    cerebras_base_url: str = os.getenv("CEREBRAS_BASE_URL", "https://api.cerebras.ai/v1").strip()
    cerebras_model: str = os.getenv("CEREBRAS_MODEL", "llama3.1-8b").strip()

    llm_temperature: float = 0.0
    llm_max_tokens: int = 600

    REFUSAL_TEXT: str = "I don't know from these sources."

    @property
    def active_llm_creds(self) -> tuple[str, str, str]:
        """Return (api_key, base_url, model) for the active LLM provider."""
        if self.llm_provider == "cerebras" and self.cerebras_api_key:
            return self.cerebras_api_key, self.cerebras_base_url, self.cerebras_model
        if self.groq_api_key:
            return self.groq_api_key, self.groq_base_url, self.groq_model
        if self.cerebras_api_key:
            return self.cerebras_api_key, self.cerebras_base_url, self.cerebras_model
        raise RuntimeError("Missing LLM API key: set GROQ_API_KEY or CEREBRAS_API_KEY in .env")


CONFIG = AppConfig()
