"""Environment-driven configuration (Requirement 13.3, 16.3).

Single source of settings for both the API and the ingestion job. The
ingestion job imports this module so that the embedding model name can
never drift between index time and query time — if those disagree,
retrieval silently returns nonsense rather than failing loudly.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Repo root, so .env resolves regardless of the working directory a
# process was launched from.
REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Database ---
    database_url: str = "postgresql://differ:differ@localhost:5432/differ"

    # --- LLM ---
    # Empty means the app falls back to FakeLLMGateway, which returns
    # scripted responses. Everything downstream of the gateway still runs.
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"

    # --- Embeddings ---
    # Must be identical between ingestion and query time (Req 13.3). Which
    # column is searched follows from this name (EMBEDDING_COLUMNS below), so
    # switching models, and rolling back, is this one setting.
    embedding_model: str = "sentence-transformers/all-mpnet-base-v2"
    embedding_dimensions: int = 768

    # --- Survey wording (Phase 5) ---
    # Ask the router and decomposition for codebook-style wording of each
    # topic and search it too. Off: on the retrieval test set it lowered
    # top-5 from 36 to 33 of 45 with e5, because the model mostly repeated
    # the researcher's words. Off sends exactly the prompts GitHub main sends.
    survey_terms_enabled: bool = False

    # --- Reranker (Phase 7) ---
    # A cross-encoder that reorders each concept's top fused candidates.
    # Empty = off. The model must be baked into the Docker image.
    reranker_model: str = ""

    # --- Ingestion ---
    nhis_data_dir: Path = Path("/Users/pukhraj/Desktop/Chatbot/Dataset")

    # Abort the load for a survey year if fewer than this many variables
    # parse out of its codebook (Req 9.2). Real years yield ~600+.
    ingest_min_variables: int = 100

    # --- Rate limiting ---
    rate_limit_max: int = 50
    rate_limit_window_seconds: int = 3600

    # --- HTTP ---
    frontend_origin: str = "http://localhost:5173"

    # Comma-separated list of UI origins allowed by CORS. Deployed, this is the
    # web app's production URL (plus any other domain it is served from).
    # See services.api.main.allowed_origins.

    # Shared secret the Next.js server-side proxy sends as X-Api-Secret.
    # Empty (local dev) = gate off. Set it in production so the public API URL
    # cannot be called directly to spend the LLM quota.
    # See services.api.middleware.shared_secret.
    api_shared_secret: str = ""

    @property
    def has_real_llm(self) -> bool:
        return bool(self.groq_api_key.strip())

    @property
    def embedding_column(self) -> str:
        """The vector column built with `embedding_model`."""
        return column_for_model(self.embedding_model)


#: Vector column -> the model whose vectors it holds, in both
#: codebook_variables and sections. Each column is filled by ingestion and by
#: jobs/ingest/backfill_embeddings.py, and the filling model is recorded in the
#: embedding_columns table; the API refuses to start if that record and this
#: mapping disagree. Keeping the old column is what makes rollback a setting.
EMBEDDING_COLUMNS: dict[str, str] = {
    "embedding": "sentence-transformers/all-mpnet-base-v2",
    "embedding_v2": "intfloat/e5-base-v2",
}

#: Text prepended to queries and to indexed passages. Models trained for
#: search expect them: e5 was trained on "query: " / "passage: " pairs and
#: retrieves noticeably worse without them.
MODEL_PREFIXES: dict[str, tuple[str, str]] = {
    "sentence-transformers/all-mpnet-base-v2": ("", ""),
    "intfloat/e5-base-v2": ("query: ", "passage: "),
    "BAAI/bge-base-en-v1.5": (
        "Represent this sentence for searching relevant passages: ",
        "",
    ),
}


def column_for_model(model_name: str) -> str:
    for column, model in EMBEDDING_COLUMNS.items():
        if model == model_name:
            return column
    raise ValueError(
        f"EMBEDDING_MODEL {model_name!r} has no vector column. Known: "
        + ", ".join(f"{m} ({c})" for c, m in EMBEDDING_COLUMNS.items())
    )


def prefixes_for_model(model_name: str) -> tuple[str, str]:
    """(query prefix, passage prefix) for a model; none if unknown."""
    return MODEL_PREFIXES.get(model_name, ("", ""))


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
