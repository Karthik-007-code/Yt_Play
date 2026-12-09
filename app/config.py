from functools import lru_cache
from ipaddress import ip_network
from urllib.parse import urlsplit

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
        hide_input_in_errors=True,
    )

    groq_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("groq_api_key", "GROQ_API_KEY"),
    )
    groq_model: str = Field(
        default="llama-3.3-70b-versatile",
        validation_alias=AliasChoices("groq_model", "GROQ_MODEL"),
    )

    gemini_api_key: str = Field(
        default="",
        validation_alias=AliasChoices(
            "gemini_api_key", "GEMINI_API_KEY", "GOOGLE_API_KEY"
        ),
    )
    gemini_embed_model: str = Field(
        default="gemini-embedding-001",
        validation_alias=AliasChoices("gemini_embed_model", "GEMINI_EMBED_MODEL"),
    )
    embed_dim: int = Field(
        default=768,
        ge=1,
        le=3072,
        validation_alias=AliasChoices("embed_dim", "EMBED_DIM"),
    )

    qdrant_url: str = Field(
        default="",
        validation_alias=AliasChoices("qdrant_url", "QDRANT_URL"),
    )
    qdrant_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("qdrant_api_key", "QDRANT_API_KEY"),
    )
    qdrant_collection: str = Field(
        default="play_tube",
        validation_alias=AliasChoices("qdrant_collection", "QDRANT_COLLECTION"),
    )

    workspace_db_path: str = "data/playtube.sqlite3"
    session_secure: bool = False
    session_ttl_seconds: int = Field(default=604800, ge=300, le=2592000)
    allow_signup: bool = True

    max_playlist_videos: int = Field(
        default=50,
        ge=1,
        le=500,
        validation_alias=AliasChoices("max_playlist_videos", "MAX_PLAYLIST_VIDEOS"),
    )
    ingest_concurrency: int = Field(
        default=3,
        ge=1,
        le=10,
        validation_alias=AliasChoices("ingest_concurrency", "INGEST_CONCURRENCY"),
    )
    relevance_threshold: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        validation_alias=AliasChoices("relevance_threshold", "RELEVANCE_THRESHOLD"),
    )
    max_question_length: int = Field(
        default=2000,
        ge=10,
        le=10000,
        validation_alias=AliasChoices("max_question_length", "MAX_QUESTION_LENGTH"),
    )
    cors_origins: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices("cors_origins", "CORS_ORIGINS"),
    )

    rate_limit_enabled: bool = True
    trusted_proxy_networks: list[str] = Field(default_factory=list)
    public_origin: str | None = None
    login_rate_limit: int = Field(default=5, ge=1, le=2592000)
    login_rate_window_seconds: int = Field(default=60, ge=1, le=2592000)
    signup_rate_limit: int = Field(default=3, ge=1, le=2592000)
    signup_rate_window_seconds: int = Field(default=600, ge=1, le=2592000)
    chat_rate_limit: int = Field(default=20, ge=1, le=2592000)
    chat_rate_window_seconds: int = Field(default=60, ge=1, le=2592000)
    ingest_rate_limit: int = Field(default=5, ge=1, le=2592000)
    ingest_rate_window_seconds: int = Field(default=60, ge=1, le=2592000)
    delete_rate_limit: int = Field(default=10, ge=1, le=2592000)
    delete_rate_window_seconds: int = Field(default=60, ge=1, le=2592000)
    job_rate_limit: int = Field(default=120, ge=1, le=2592000)
    job_rate_window_seconds: int = Field(default=60, ge=1, le=2592000)
    private_rate_limit: int = Field(default=120, ge=1, le=2592000)
    private_rate_window_seconds: int = Field(default=60, ge=1, le=2592000)
    daily_chat_quota: int = Field(default=100, ge=1, le=2592000)
    daily_ingest_job_quota: int = Field(default=10, ge=1, le=2592000)
    daily_video_ingest_quota: int = Field(default=100, ge=1, le=2592000)
    max_stored_videos_per_tenant: int = Field(default=200, ge=1, le=10000)
    max_playlists_per_tenant: int = Field(default=20, ge=1, le=2592000)
    max_active_jobs_per_tenant: int = Field(default=2, ge=1, le=100)
    max_global_queued_jobs: int = Field(default=50, ge=1, le=1000)
    max_retained_jobs: int = Field(default=1000, ge=1, le=10000)
    job_retention_seconds: int = Field(default=86400, ge=1, le=2592000)
    failed_job_retention_seconds: int = Field(default=86400, ge=1, le=2592000)
    job_cleanup_interval_seconds: int = Field(default=300, ge=1, le=86400)
    job_execution_timeout_seconds: int = Field(default=1800, ge=1, le=86400)
    job_shutdown_timeout_seconds: int = Field(default=15, ge=1, le=120)
    idempotency_ttl_seconds: int = Field(default=86400, ge=1, le=2592000)
    health_check_timeout_seconds: int = Field(default=3, ge=1, le=30)
    health_check_cache_seconds: int = Field(default=15, ge=1, le=300)
    index_cleanup_grace_seconds: int = Field(default=300, ge=1, le=2592000)
    max_api_body_bytes: int = Field(default=1048576, ge=1024, le=10485760)
    max_concurrent_password_checks: int = Field(default=4, ge=1, le=16)
    max_concurrent_chat_requests: int = Field(default=12, ge=1, le=64)
    max_transcript_chars: int = Field(default=2000000, ge=1, le=20000000)
    max_video_chunks: int = Field(default=2000, ge=1, le=5000)

    @field_validator("trusted_proxy_networks")
    @classmethod
    def validate_networks(cls, values: list[str]) -> list[str]:
        for value in values:
            if ip_network(value).prefixlen == 0:
                raise ValueError("Use explicit trusted proxy networks.")
        return values

    @field_validator("public_origin", "cors_origins")
    @classmethod
    def validate_origins(cls, value):
        for origin in value if isinstance(value, list) else [value] if value else []:
            url = urlsplit(origin)
            if (
                url.scheme not in {"http", "https"}
                or not url.hostname
                or url.username
                or url.password
                or url.path
                or url.query
                or url.fragment
                or "*" in origin
            ):
                raise ValueError("Use explicit HTTP origins without a trailing slash.")
        return value

    @field_validator("qdrant_url")
    @classmethod
    def validate_qdrant_url(cls, value: str) -> str:
        value = value.strip()
        if value:
            url = urlsplit(value)
            if (
                url.scheme not in {"http", "https"}
                or not url.hostname
                or url.username
                or url.password
                or url.query
                or url.fragment
            ):
                raise ValueError(
                    "Use an HTTP(S) Qdrant URL without credentials, query or fragment."
                )
            if url.port == 0:
                raise ValueError("Qdrant port must be positive.")
        return value

    @model_validator(mode="after")
    def validate_cookie_origin(self):
        if (
            self.session_secure
            and self.public_origin
            and not self.public_origin.startswith("https://")
        ):
            raise ValueError("Secure sessions require an HTTPS public origin.")
        return self

    def missing_required_keys(self) -> list[str]:
        """Return names of any required environment variables that are blank."""
        required = {
            "GROQ_API_KEY": self.groq_api_key,
            "GEMINI_API_KEY (or GOOGLE_API_KEY)": self.gemini_api_key,
            "QDRANT_URL": self.qdrant_url,
            "QDRANT_API_KEY": self.qdrant_api_key,
        }
        return [name for name, val in required.items() if not val or not val.strip()]

    def validate_required_keys(self) -> None:
        """Raise RuntimeError if any required configuration key is missing."""
        missing = self.missing_required_keys()
        if missing:
            raise RuntimeError(
                "Missing required environment variables in .env or environment: "
                + ", ".join(missing)
            )

    def keys_configured(self) -> dict[str, bool]:
        """Return boolean status of configured credentials without exposing secrets."""
        return {
            "groq_api_key": bool(self.groq_api_key.strip()),
            "gemini_api_key": bool(self.gemini_api_key.strip()),
            "qdrant_url": bool(self.qdrant_url.strip()),
            "qdrant_api_key": bool(self.qdrant_api_key.strip()),
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load, validate, and cache application settings."""
    settings = Settings()
    settings.validate_required_keys()
    return settings
