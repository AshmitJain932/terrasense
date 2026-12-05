"""Relational schema (PostgreSQL + PostGIS). Rasters are NOT stored here, only their metadata, footprints and hashes.

Every tenant-owned table carries ``org_id`` and every query in the API layer filters on it (multi-tenant isolation).
All geometries are EPSG:4326 with GiST indexes (GeoAlchemy2 creates them by default).
"""
from __future__ import annotations

import enum
import uuid
from datetime import datetime, timezone

from geoalchemy2 import Geometry
from sqlalchemy import (JSON, Boolean, DateTime, Enum, Float, ForeignKey, Index, Integer, String, Text,
                        UniqueConstraint, BigInteger)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> uuid.UUID:
    return uuid.uuid4()


JSONType = JSON().with_variant(JSONB(), "postgresql")


class Base(DeclarativeBase):
    pass


class Role(str, enum.Enum):
    admin = "admin"        # manage org, members, everything below
    analyst = "analyst"    # create projects/areas, ingest imagery, run analyses, generate reports
    reviewer = "reviewer"  # review (approve/reject/inconclusive) observations
    viewer = "viewer"      # read-only


class JobStatus(str, enum.Enum):
    queued = "queued"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"
    cancelled = "cancelled"


class EvidenceLevel(str, enum.Enum):
    high = "high"
    medium = "medium"
    low = "low"
    unusable = "unusable"


class SystemAssessment(str, enum.Enum):
    """Automated verification status - NEVER merged with model confidence or evidence quality."""
    supported = "supported"                    # calibrated prob high, evidence adequate, no contradiction
    corroborated = "corroborated"              # supported AND an independent source/time agrees
    contradicted = "contradicted"              # an independent source or later observation contradicts
    insufficient_evidence = "insufficient_evidence"  # abstain: "Insufficient evidence for a reliable conclusion."
    likely_false_positive = "likely_false_positive"  # a specific alternative explanation dominates


class ReviewStatus(str, enum.Enum):
    pending = "pending"
    approved = "approved"
    rejected = "rejected"
    inconclusive = "inconclusive"
    needs_more_evidence = "needs_more_evidence"


class Organisation(Base):
    __tablename__ = "organisations"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(200))
    slug: Mapped[str] = mapped_column(String(80), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class User(Base):
    __tablename__ = "users"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_id)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(200), default="")
    password_hash: Mapped[str] = mapped_column(String(255))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    failed_logins: Mapped[int] = mapped_column(Integer, default=0)
    locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    memberships: Mapped[list["Membership"]] = relationship(back_populates="user", cascade="all, delete-orphan")


class Membership(Base):
    __tablename__ = "memberships"
    __table_args__ = (UniqueConstraint("user_id", "org_id"),)
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_id)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    org_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("organisations.id", ondelete="CASCADE"), index=True)
    role: Mapped[Role] = mapped_column(Enum(Role, name="role"))
    user: Mapped[User] = relationship(back_populates="memberships")
    org: Mapped[Organisation] = relationship()


class Project(Base):
    __tablename__ = "projects"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_id)
    org_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("organisations.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text, default="")
    domain: Mapped[str] = mapped_column(String(50), default="infrastructure")  # infrastructure | disaster | environment
    created_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Area(Base):
    """Area of interest. Owns a Temporal Earth Memory (its observation history)."""
    __tablename__ = "areas"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_id)
    org_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("organisations.id", ondelete="CASCADE"), index=True)
    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    geom = mapped_column(Geometry("POLYGON", srid=4326, spatial_index=True))
    area_km2: Mapped[float] = mapped_column(Float)
    utm_epsg: Mapped[int] = mapped_column(Integer)  # analysis grid CRS chosen at creation
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ImageryAsset(Base):
    """One raster (scene subset) in object storage, with full sensor + provenance metadata."""
    __tablename__ = "imagery_assets"
    __table_args__ = (Index("ix_assets_area_time", "area_id", "acquired_at"),
                      UniqueConstraint("org_id", "area_id", "sha256", name="uq_asset_content"))
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_id)
    org_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("organisations.id", ondelete="CASCADE"), index=True)
    project_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=True)
    area_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("areas.id", ondelete="CASCADE"), nullable=True)
    provider: Mapped[str] = mapped_column(String(50))       # earth-search | planetary-computer | cdse | upload
    collection: Mapped[str] = mapped_column(String(100))
    external_id: Mapped[str | None] = mapped_column(String(300), nullable=True)
    source_href: Mapped[str | None] = mapped_column(Text, nullable=True)
    sensor: Mapped[str] = mapped_column(String(50))          # sentinel-2 | sentinel-1 | landsat | dem | unknown
    platform: Mapped[str | None] = mapped_column(String(50), nullable=True)
    processing_level: Mapped[str | None] = mapped_column(String(50), nullable=True)
    acquired_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, index=True)
    footprint = mapped_column(Geometry("POLYGON", srid=4326, spatial_index=True))
    crs: Mapped[str] = mapped_column(String(64))
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    transform: Mapped[list] = mapped_column(JSONType)
    resolution_m: Mapped[float] = mapped_column(Float)
    band_names: Mapped[list] = mapped_column(JSONType)
    dtype: Mapped[str] = mapped_column(String(20))
    nodata: Mapped[float | None] = mapped_column(Float, nullable=True)
    cloud_cover: Mapped[float | None] = mapped_column(Float, nullable=True)       # provider-reported, scene-level
    valid_fraction: Mapped[float | None] = mapped_column(Float, nullable=True)     # measured within the area
    clear_fraction: Mapped[float | None] = mapped_column(Float, nullable=True)     # measured: valid & not cloud/shadow
    storage_uri: Mapped[str] = mapped_column(Text)
    sha256: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    meta: Mapped[dict] = mapped_column(JSONType, default=dict)     # sanitised provider metadata (never executed)
    quality: Mapped[dict] = mapped_column(JSONType, default=dict)  # measured quality indicators
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    ingested_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)


class ProcessingJob(Base):
    __tablename__ = "processing_jobs"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_id)
    org_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("organisations.id", ondelete="CASCADE"), index=True)
    project_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=True)
    kind: Mapped[str] = mapped_column(String(50))   # ingest_stac | analysis | temporal_memory | report
    status: Mapped[JobStatus] = mapped_column(Enum(JobStatus, name="job_status"), default=JobStatus.queued, index=True)
    params: Mapped[dict] = mapped_column(JSONType, default=dict)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    message: Mapped[str] = mapped_column(Text, default="")
    result: Mapped[dict] = mapped_column(JSONType, default=dict)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    locked_by: Mapped[str | None] = mapped_column(String(100), nullable=True)
    created_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ModelVersion(Base):
    __tablename__ = "model_versions"
    __table_args__ = (UniqueConstraint("name", "version_id"),)
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(100))
    version_id: Mapped[str] = mapped_column(String(64))  # content hash of weights + calibration
    kind: Mapped[str] = mapped_column(String(50))        # change_detection | verifier | sar_change
    architecture: Mapped[str] = mapped_column(String(100))
    card: Mapped[dict] = mapped_column(JSONType, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Analysis(Base):
    """One TerraMind Verify run: before/after comparison of an area, with full provenance."""
    __tablename__ = "analyses"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_id)
    org_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("organisations.id", ondelete="CASCADE"), index=True)
    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    area_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("areas.id", ondelete="CASCADE"), index=True)
    job_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("processing_jobs.id", ondelete="SET NULL"), nullable=True)
    before_asset_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("imagery_assets.id", ondelete="RESTRICT"))
    after_asset_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("imagery_assets.id", ondelete="RESTRICT"))
    sar_before_asset_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("imagery_assets.id", ondelete="RESTRICT"), nullable=True)
    sar_after_asset_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("imagery_assets.id", ondelete="RESTRICT"), nullable=True)
    model_version_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("model_versions.id"), nullable=True)
    status: Mapped[JobStatus] = mapped_column(Enum(JobStatus, name="job_status"), default=JobStatus.queued)
    config: Mapped[dict] = mapped_column(JSONType, default=dict)
    config_hash: Mapped[str] = mapped_column(String(64), default="")
    summary: Mapped[dict] = mapped_column(JSONType, default=dict)
    provenance: Mapped[dict] = mapped_column(JSONType, default=dict)
    artifacts: Mapped[dict] = mapped_column(JSONType, default=dict)   # storage URIs of probability/uncertainty rasters
    created_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ChangeObservation(Base):
    """A detected change object with the three separate trust axes."""
    __tablename__ = "change_observations"
    __table_args__ = (Index("ix_obs_area_dates", "area_id", "after_date"),)
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_id)
    org_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("organisations.id", ondelete="CASCADE"), index=True)
    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    area_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("areas.id", ondelete="CASCADE"), index=True)
    analysis_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), index=True)
    ref: Mapped[str] = mapped_column(String(32), index=True)   # short human-readable citation key, e.g. OBS-3F2A9C
    geom = mapped_column(Geometry("POLYGON", srid=4326, spatial_index=True))
    area_m2: Mapped[float] = mapped_column(Float)
    category: Mapped[str] = mapped_column(String(50))   # spectral character of the change (measured, not inferred use)
    before_date: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    after_date: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    # Axis 1: model confidence (calibrated object-level probability that this object is real change)
    model_confidence: Mapped[float] = mapped_column(Float)
    pixel_probability_mean: Mapped[float] = mapped_column(Float)
    epistemic_uncertainty: Mapped[float] = mapped_column(Float)
    # Axis 2: evidence quality (measured data quality; independent of the model)
    evidence_quality: Mapped[float] = mapped_column(Float)
    evidence_level: Mapped[EvidenceLevel] = mapped_column(Enum(EvidenceLevel, name="evidence_level"))
    quality_breakdown: Mapped[dict] = mapped_column(JSONType, default=dict)
    # Axis 3: verification status (system assessment + separate human review)
    system_assessment: Mapped[SystemAssessment] = mapped_column(Enum(SystemAssessment, name="system_assessment"))
    assessment_reasons: Mapped[list] = mapped_column(JSONType, default=list)
    review_status: Mapped[ReviewStatus] = mapped_column(Enum(ReviewStatus, name="review_status"),
                                                        default=ReviewStatus.pending, index=True)
    alternative_explanations: Mapped[list] = mapped_column(JSONType, default=list)
    temporal_evidence: Mapped[dict] = mapped_column(JSONType, default=dict)
    sensor_evidence: Mapped[dict] = mapped_column(JSONType, default=dict)
    spectral_evidence: Mapped[dict] = mapped_column(JSONType, default=dict)
    evidence_assets: Mapped[list] = mapped_column(JSONType, default=list)  # asset ids that support this record
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class VerificationRecord(Base):
    """Append-only human review history."""
    __tablename__ = "verification_records"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_id)
    org_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("organisations.id", ondelete="CASCADE"), index=True)
    observation_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("change_observations.id", ondelete="CASCADE"), index=True)
    reviewer_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    previous_status: Mapped[ReviewStatus] = mapped_column(Enum(ReviewStatus, name="review_status"))
    decision: Mapped[ReviewStatus] = mapped_column(Enum(ReviewStatus, name="review_status"))
    comment: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class TemporalSample(Base):
    """Temporal Earth Memory: one per (area, acquisition). Summary statistics measured on the area grid."""
    __tablename__ = "temporal_samples"
    __table_args__ = (UniqueConstraint("area_id", "asset_id"), Index("ix_ts_area_time", "area_id", "acquired_at"))
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_id)
    org_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("organisations.id", ondelete="CASCADE"), index=True)
    area_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("areas.id", ondelete="CASCADE"))
    asset_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("imagery_assets.id", ondelete="CASCADE"))
    acquired_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    sensor: Mapped[str] = mapped_column(String(50))
    valid_fraction: Mapped[float] = mapped_column(Float)
    clear_fraction: Mapped[float] = mapped_column(Float)
    stats: Mapped[dict] = mapped_column(JSONType, default=dict)   # index means/percentiles over clear pixels
    usable: Mapped[bool] = mapped_column(Boolean, default=True)


class TemporalEvent(Base):
    """Area-level event history derived from observations (candidate -> confirmed/transient/reverted)."""
    __tablename__ = "temporal_events"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_id)
    org_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("organisations.id", ondelete="CASCADE"), index=True)
    area_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("areas.id", ondelete="CASCADE"), index=True)
    observation_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("change_observations.id", ondelete="SET NULL"), nullable=True)
    event_type: Mapped[str] = mapped_column(String(50))
    status: Mapped[str] = mapped_column(String(30))     # candidate | persistent | transient | insufficient_data
    first_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    last_checked: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    details: Mapped[dict] = mapped_column(JSONType, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Report(Base):
    __tablename__ = "reports"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_id)
    org_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("organisations.id", ondelete="CASCADE"), index=True)
    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    analysis_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), nullable=True)
    title: Mapped[str] = mapped_column(String(300))
    storage_uri: Mapped[str] = mapped_column(Text)
    sha256: Mapped[str] = mapped_column(String(64))
    params: Mapped[dict] = mapped_column(JSONType, default=dict)
    created_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AuditLog(Base):
    """Append-only, hash-chained audit trail (tamper-evident: each row commits to the previous row's hash)."""
    __tablename__ = "audit_logs"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    org_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True, index=True)
    user_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    action: Mapped[str] = mapped_column(String(100))
    resource_type: Mapped[str] = mapped_column(String(50), default="")
    resource_id: Mapped[str] = mapped_column(String(100), default="")
    details: Mapped[dict] = mapped_column(JSONType, default=dict)
    ip: Mapped[str] = mapped_column(String(64), default="")
    prev_hash: Mapped[str] = mapped_column(String(64), default="")
    row_hash: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
