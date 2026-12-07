"""Runtime configuration. All secrets come from the environment (or a .env file excluded from git)."""

from __future__ import annotations

import pathlib
import secrets
from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TERRAMIND_", env_file=".env", extra="ignore")

    env: str = Field("development", description="development | test | production")
    database_url: str = "postgresql+psycopg://terramind:terramind_dev@localhost:5432/terramind"
    # JWT signing key. In production this MUST be provided; in development an ephemeral key is generated.
    secret_key: str = Field(default_factory=lambda: secrets.token_urlsafe(48))
    access_token_minutes: int = 60
    storage_dir: pathlib.Path = REPO_ROOT / "var" / "storage"
    models_dir: pathlib.Path = REPO_ROOT / "models"
    change_model: str = "s2_siam_resnet18_ssl4eo_cv14"  # D19: 14-city cross-validation protocol (research/runs/cv5)
    verifier_model: str = "s2_object_verifier"
    max_upload_mb: int = 512
    max_raster_pixels: int = 12_000 * 12_000
    rate_limit_per_minute: int = 240
    auth_rate_limit_per_minute: int = 20
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:8000"]
    allow_registration: bool = True
    # Provider toggles. Network providers can be disabled for air-gapped / on-premise deployments.
    offline_mode: bool = False
    earth_search_url: str = "https://earth-search.aws.element84.com/v1"
    planetary_computer_url: str = "https://planetarycomputer.microsoft.com/api/stac/v1"
    cdse_stac_url: str = "https://catalogue.dataspace.copernicus.eu/stac"
    cdse_username: str | None = None
    cdse_password: str | None = None
    nasa_power_url: str = "https://power.larc.nasa.gov/api/temporal/daily/point"
    anthropic_api_key: str | None = None
    assistant_model: str = "claude-opus-5-5"
    frontend_dist: pathlib.Path = REPO_ROOT / "frontend" / "dist"

    @field_validator("secret_key")
    @classmethod
    def _key_len(cls, v: str) -> str:
        if len(v) < 32:
            raise ValueError("TERRAMIND_SECRET_KEY must be at least 32 characters")
        return v

    def assert_production_safe(self) -> None:
        if self.env == "production":
            import os

            if "TERRAMIND_SECRET_KEY" not in os.environ:
                raise RuntimeError("TERRAMIND_SECRET_KEY must be set explicitly in production")
            if "terramind_dev" in self.database_url:
                raise RuntimeError("development database credentials must not be used in production")


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.assert_production_safe()
    s.storage_dir.mkdir(parents=True, exist_ok=True)
    return s
