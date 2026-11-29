"""Application settings loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from typing import Self
from urllib.parse import quote_plus

from pydantic import Field, computed_field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings with safe local defaults."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    postgres_user: str = Field(default="finrag")
    postgres_password: str = Field(default="finrag_secret")
    postgres_host: str = Field(default="localhost")
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    postgres_db: str = Field(default="finrag_db")
    database_url_override: str | None = Field(
        default=None,
        validation_alias="DATABASE_URL",
    )

    db_pool_min_size: int = Field(default=2, ge=1)
    db_pool_max_size: int = Field(default=10, ge=1)

    embedding_model_name: str = Field(
        default="sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    )
    embedding_dimension: int = Field(default=768, ge=1)
    fts_language: str = Field(default="portuguese", pattern=r"^[a-z_]+$")

    google_api_key: str = Field(default="")
    mlflow_tracking_uri: str = Field(default="http://localhost:5000")

    @model_validator(mode="after")
    def validate_pool_bounds(self) -> Self:
        """Ensure maximum pool size is not smaller than minimum pool size."""
        if self.db_pool_max_size < self.db_pool_min_size:
            raise ValueError("db_pool_max_size must be greater than or equal to db_pool_min_size.")
        return self

    @computed_field
    @property
    def database_url(self) -> str:
        """Return explicit DATABASE_URL or build a PostgreSQL DSN from components."""
        if self.database_url_override:
            return self.database_url_override
        user = quote_plus(self.postgres_user)
        password = quote_plus(self.postgres_password)
        return (
            f"postgresql://{user}:{password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
