from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM keys — set one or both; Gemini takes priority if both are set
    anthropic_api_key: str = Field("", alias="ANTHROPIC_API_KEY")
    gemini_api_key: str = Field("", alias="GEMINI_API_KEY")
    gemini_model: str = Field("gemini-2.5-flash", alias="GEMINI_MODEL")
    llm_provider_order: str = Field("gemini,anthropic", alias="LLM_PROVIDER_ORDER")
    llm_circuit_failure_threshold: int = Field(3, alias="LLM_CIRCUIT_FAILURE_THRESHOLD")
    llm_circuit_recovery_seconds: int = Field(60, alias="LLM_CIRCUIT_RECOVERY_SECONDS")
    llm_daily_request_limit: int = Field(0, alias="LLM_DAILY_REQUEST_LIMIT")
    llm_minute_request_limit: int = Field(0, alias="LLM_MINUTE_REQUEST_LIMIT")
    gemini_input_cost_per_million: float = Field(0.0, alias="GEMINI_INPUT_COST_PER_MILLION")
    gemini_output_cost_per_million: float = Field(0.0, alias="GEMINI_OUTPUT_COST_PER_MILLION")
    anthropic_input_cost_per_million: float = Field(3.0, alias="ANTHROPIC_INPUT_COST_PER_MILLION")
    anthropic_output_cost_per_million: float = Field(15.0, alias="ANTHROPIC_OUTPUT_COST_PER_MILLION")

    # Postgres
    postgres_host: str = Field("localhost", alias="POSTGRES_HOST")
    postgres_port: int = Field(5432, alias="POSTGRES_PORT")
    postgres_db: str = Field("researchpal", alias="POSTGRES_DB")
    postgres_user: str = Field("researchpal", alias="POSTGRES_USER")
    postgres_password: str = Field("researchpal", alias="POSTGRES_PASSWORD")

    # Data dirs
    data_raw_dir: Path = Field(Path("data/raw"), alias="DATA_RAW_DIR")
    data_processed_dir: Path = Field(Path("data/processed"), alias="DATA_PROCESSED_DIR")
    eval_set_path: Path = Field(Path("data/eval/eval_set.jsonl"), alias="EVAL_SET_PATH")

    # Embedder
    embedder_device: str = Field("cpu", alias="EMBEDDER_DEVICE")
    embedder_batch_size: int = Field(32, alias="EMBEDDER_BATCH_SIZE")

    # Retrieval
    rrf_k_constant: int = Field(20, alias="RRF_K_CONSTANT")
    confidence_threshold: float = Field(0.30, alias="CONFIDENCE_THRESHOLD")
    k_min: int = Field(5, alias="K_MIN")
    k_max: int = Field(20, alias="K_MAX")
    k_base: int = Field(10, alias="K_BASE")
    bm25_weight: float = Field(0.75, alias="BM25_WEIGHT")
    dense_weight: float = Field(1.0, alias="DENSE_WEIGHT")
    retrieval_candidate_multiplier: int = Field(3, alias="RETRIEVAL_CANDIDATE_MULTIPLIER")
    reranker_enabled: bool = Field(False, alias="RERANKER_ENABLED")
    reranker_model: str = Field(
        "cross-encoder/ms-marco-MiniLM-L-6-v2", alias="RERANKER_MODEL"
    )
    reranker_weight: float = Field(0.65, alias="RERANKER_WEIGHT")
    query_expansion_enabled: bool = Field(False, alias="QUERY_EXPANSION_ENABLED")
    retrieval_cache_ttl_seconds: int = Field(300, alias="RETRIEVAL_CACHE_TTL_SECONDS")
    neighbor_window: int = Field(0, alias="NEIGHBOR_WINDOW")

    # Generation
    claude_max_tokens: int = Field(2048, alias="CLAUDE_MAX_TOKENS")
    claude_temperature: float = Field(0.2, alias="CLAUDE_TEMPERATURE")

    @property
    def provider_order(self) -> list[str]:
        return [name.strip().lower() for name in self.llm_provider_order.split(",") if name.strip()]

    # API
    cors_origins: list[str] = Field(
        default=["http://localhost:3000", "http://localhost:8000"],
        alias="CORS_ORIGINS",
    )

    @property
    def postgres_dsn(self) -> str:
        return (
            f"host={self.postgres_host} "
            f"port={self.postgres_port} "
            f"dbname={self.postgres_db} "
            f"user={self.postgres_user} "
            f"password={self.postgres_password}"
        )


settings = Settings()
