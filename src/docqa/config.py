import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

_POPPLER_PATH = r"C:\poppler-bin\poppler-25.12.0\Library\bin"
if os.path.exists(_POPPLER_PATH):
    os.environ["PATH"] += os.pathsep + _POPPLER_PATH


@dataclass(frozen=True)
class Settings:
    hf_token: str = field(default_factory=lambda: os.getenv("HF_TOKEN", ""))
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    model_name: str = "vidore/colqwen2-v1.0"
    embedding_dim: int = 128
    batch_size: int = 4

    qdrant_path: str = "./qdrant_banco_prod"
    collection_name: str = "contratos_bancarios"

    postgres_dsn: str = field(
        default_factory=lambda: os.getenv(
            "POSTGRES_DSN",
            "postgresql://postgres:docqa@localhost:5432/docqa",
        )
    )

    docs_path: str = field(default_factory=lambda: os.getenv("DOCS_PATH", ""))

    argus_model_name: str = "DataScience-UIBK/Argus-Colqwen3.5-4b-v0"
    argus_batch_size: int = 2  # conservador: Argus-4B ocupa ~9.4 GB bf16

    # --- Audit pipeline (text/chunk path) ---
    text_embedding_model: str = field(
        default_factory=lambda: os.getenv("TEXT_EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B")
    )
    text_embedding_dim: int = field(
        default_factory=lambda: int(os.getenv("TEXT_EMBEDDING_DIM", "1024"))
    )

    # --- Phase 1 VLM backbone (scanned pages) ---
    # Which DocumentParser handles scanned pages: "claude" | "paddleocr_vl" | "none".
    vlm_parser_backbone: str = field(
        default_factory=lambda: os.getenv("VLM_PARSER_BACKBONE", "claude")
    )
    vlm_render_dpi: int = field(default_factory=lambda: int(os.getenv("VLM_RENDER_DPI", "200")))
    # Haiku by default: full-page OCR is fast/cheap on Haiku, quality similar to Sonnet.
    vlm_parser_model: str = field(
        default_factory=lambda: os.getenv("VLM_PARSER_MODEL", "claude-haiku-4-5-20251001")
    )
    # Concurrent page parses for the (API-bound) VLM backbone. No GPU lock involved.
    vlm_parser_concurrency: int = field(
        default_factory=lambda: int(os.getenv("VLM_PARSER_CONCURRENCY", "6"))
    )
    paddleocr_vl_model: str = field(
        default_factory=lambda: os.getenv("PADDLEOCR_VL_MODEL", "PaddleOCR-VL")
    )

    # --- Audit figure description (Phase 2) ---
    # Opt-in: describe FIGURE elements with a VLM so charts become retrievable.
    # Off by default — adds one VLM call per figure.
    audit_describe_figures: bool = field(
        default_factory=lambda: os.getenv("AUDIT_DESCRIBE_FIGURES", "false").lower() == "true"
    )

    # --- Audit structure (Phase 3) ---
    # Min fraction of outline headings anchored to the text to trust the structure;
    # below this the document is chunked flat (no fake hierarchy).
    structure_min_anchor_ratio: float = field(
        default_factory=lambda: float(os.getenv("STRUCTURE_MIN_ANCHOR_RATIO", "0.6"))
    )

    # --- Audit text reranker (Phase 5) ---
    # 0.6B keeps VRAM modest alongside the embedder; bump to -4B for quality.
    chunk_reranker_model: str = field(
        default_factory=lambda: os.getenv("CHUNK_RERANKER_MODEL", "Qwen/Qwen3-Reranker-0.6B")
    )

    # --- Chat session persistence ---
    # Backend for durable chat history (incl. tool-call traces): "json" (dev,
    # a file on disk) | "redis" (prod). Falls back to json if redis unset.
    chat_session_store: str = field(
        default_factory=lambda: os.getenv("CHAT_SESSION_STORE", "json")
    )
    chat_sessions_path: str = field(
        default_factory=lambda: os.getenv("CHAT_SESSIONS_PATH", "./data/chat_sessions.json")
    )
    redis_url: str = field(
        default_factory=lambda: os.getenv("REDIS_URL", "redis://localhost:6379/0")
    )
    redis_session_prefix: str = field(
        default_factory=lambda: os.getenv("REDIS_SESSION_PREFIX", "docqa:chat:")
    )


settings = Settings()
