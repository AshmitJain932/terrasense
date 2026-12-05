"""Pydantic request/response models. All inputs are validated here before reaching services."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


class _Out(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class RegisterIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=256)
    full_name: str = Field(default="", max_length=200)
    organisation_name: str = Field(min_length=2, max_length=200)


class LoginIn(BaseModel):
    # Not EmailStr: login only looks the address up; format rules belong to registration.
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(max_length=256)


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class MembershipOut(BaseModel):
    org_id: uuid.UUID
    org_name: str
    role: str


class MeOut(BaseModel):
    id: uuid.UUID
    email: str
    full_name: str
    memberships: list[MembershipOut]


class MemberIn(BaseModel):
    email: EmailStr
    role: Literal["admin", "analyst", "reviewer", "viewer"]
    full_name: str = Field(default="", max_length=200)
    password: str | None = Field(default=None, max_length=256, description="initial password for a new user")


class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=5000)
    domain: Literal["infrastructure", "disaster", "environment", "agriculture", "other"] = "infrastructure"


class ProjectOut(_Out):
    id: uuid.UUID
    name: str
    description: str
    domain: str
    created_at: datetime


class AreaIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    geometry: dict[str, Any] = Field(description="GeoJSON Polygon in EPSG:4326 (lon, lat)")


class AreaOut(BaseModel):
    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    geometry: dict[str, Any]
    area_km2: float
    utm_epsg: int
    created_at: datetime


class SceneSearchIn(BaseModel):
    collection: Literal["sentinel-2-l2a", "sentinel-1-rtc", "landsat-c2-l2"] = "sentinel-2-l2a"
    start: datetime
    end: datetime
    max_cloud: float | None = Field(default=None, ge=0, le=100)
    limit: int = Field(default=50, ge=1, le=500)

    @field_validator("end")
    @classmethod
    def _order(cls, v, info):
        if "start" in info.data and v <= info.data["start"]:
            raise ValueError("end must be after start")
        return v


class IngestIn(BaseModel):
    collection: Literal["sentinel-2-l2a", "sentinel-1-rtc", "landsat-c2-l2"]
    item_ids: list[str] = Field(min_length=1, max_length=200)
    scenes: list[dict] | None = Field(default=None, description="scene refs from /search (avoids a re-search)")


class TemporalBuildIn(BaseModel):
    collection: Literal["sentinel-2-l2a", "landsat-c2-l2"] = "sentinel-2-l2a"
    start: datetime
    end: datetime
    max_cloud: float = Field(default=60, ge=0, le=100)
    max_scenes: int = Field(default=120, ge=1, le=400)


class AssetOut(_Out):
    id: uuid.UUID
    area_id: uuid.UUID | None
    provider: str
    collection: str
    external_id: str | None
    sensor: str
    platform: str | None
    processing_level: str | None
    acquired_at: datetime | None
    crs: str
    width: int
    height: int
    resolution_m: float
    band_names: list
    cloud_cover: float | None
    valid_fraction: float | None
    clear_fraction: float | None
    sha256: str
    size_bytes: int
    quality: dict
    meta: dict
    ingested_at: datetime


class AnalysisIn(BaseModel):
    area_id: uuid.UUID
    before_asset_id: uuid.UUID
    after_asset_id: uuid.UUID
    sar_before_asset_id: uuid.UUID | None = None
    sar_after_asset_id: uuid.UUID | None = None
    use_temporal_memory: bool = True
    use_weather_context: bool = True
    min_object_pixels: int = Field(default=6, ge=1, le=10_000)


class JobOut(_Out):
    id: uuid.UUID
    kind: str
    status: str
    progress: float
    message: str
    result: dict
    error: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class ReviewIn(BaseModel):
    decision: Literal["approved", "rejected", "inconclusive", "needs_more_evidence"]
    comment: str = Field(default="", max_length=4000)


class AssistantIn(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    project_id: uuid.UUID | None = None
    area_id: uuid.UUID | None = None


class ReportIn(BaseModel):
    analysis_id: uuid.UUID
    title: str | None = Field(default=None, max_length=300)
