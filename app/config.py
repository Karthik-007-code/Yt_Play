from functools import lru_cache

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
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
