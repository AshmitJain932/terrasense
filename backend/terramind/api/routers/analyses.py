from __future__ import annotations

import uuid

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import Response
from geoalchemy2.shape import to_shape
from shapely.geometry import mapping
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ...db.models import (
    Analysis,
    Area,
    ChangeObservation,
    EvidenceLevel,
    ImageryAsset,
    ReviewStatus,
    SystemAssessment,
    TemporalEvent,
    VerificationRecord,
)
from ...db.session import get_db
from ...geo.raster import read_grid_tiff
from ...geo.render import heat_png
from ...pipeline.verify import config_hash
from ...security.audit import audit
from ...storage import get_storage
from ..deps import OrgContext, client_ip, get_owned, require
from ..schemas import AnalysisIn, ReviewIn
from .imagery import enqueue

router = APIRouter(prefix="/api", tags=["analyses"])


def analysis_json(a: Analysis) -> dict:
    return {
        "id": str(a.id),
        "project_id": str(a.project_id),
        "area_id": str(a.area_id),
        "status": a.status.value,
        "before_asset_id": str(a.before_asset_id),
        "after_asset_id": str(a.after_asset_id),
        "sar_before_asset_id": str(a.sar_before_asset_id) if a.sar_before_asset_id else None,
        "sar_after_asset_id": str(a.sar_after_asset_id) if a.sar_after_asset_id else None,
        "job_id": str(a.job_id) if a.job_id else None,
        "config": a.config,
        "config_hash": a.config_hash,
        "summary": a.summary,
        "created_at": a.created_at.isoformat(),
        "finished_at": a.finished_at.isoformat() if a.finished_at else None,
    }


def obs_json(o: ChangeObservation, geometry: bool = True) -> dict:
    d = {
        "id": str(o.id),
        "ref": o.ref,
        "analysis_id": str(o.analysis_id),
        "area_id": str(o.area_id),
        "project_id": str(o.project_id),
        "category": o.category,
        "area_m2": round(o.area_m2, 1),
        "before_date": o.before_date.isoformat(),
        "after_date": o.after_date.isoformat(),
        "model_confidence": o.model_confidence,
        "pixel_probability_mean": o.pixel_probability_mean,
        "epistemic_uncertainty": o.epistemic_uncertainty,
        "evidence_quality": o.evidence_quality,
        "evidence_level": o.evidence_level.value,
        "quality_breakdown": o.quality_breakdown,
        "system_assessment": o.system_assessment.value,
        "assessment_reasons": o.assessment_reasons,
        "review_status": o.review_status.value,
        "alternative_explanations": o.alternative_explanations,
        "temporal_evidence": o.temporal_evidence,
        "sensor_evidence": o.sensor_evidence,
        "spectral_evidence": o.spectral_evidence,
        "evidence_assets": o.evidence_assets,
        "created_at": o.created_at.isoformat(),
    }
    g = to_shape(o.geom)
    d["centroid"] = [round(g.centroid.x, 6), round(g.centroid.y, 6)]
    if geometry:
        d["geometry"] = mapping(g)
    return d


@router.post("/analyses", status_code=202)
def create_analysis(
    body: AnalysisIn, request: Request, ctx: OrgContext = Depends(require("analyse")), db: Session = Depends(get_db)
):
    area = get_owned(db, Area, body.area_id, ctx)
    ids = [body.before_asset_id, body.after_asset_id] + [
        x for x in (body.sar_before_asset_id, body.sar_after_asset_id) if x
    ]
    for aid in ids:
        a = get_owned(db, ImageryAsset, aid, ctx)
        if a.area_id != area.id:
            raise HTTPException(422, f"asset {aid} belongs to a different area")
    if bool(body.sar_before_asset_id) != bool(body.sar_after_asset_id):
        raise HTTPException(422, "provide both SAR before and after assets, or neither")
    cfg = {
        "use_temporal_memory": body.use_temporal_memory,
        "use_weather_context": body.use_weather_context,
        "min_object_pixels": body.min_object_pixels,
    }
    an = Analysis(
        org_id=ctx.org_id,
        project_id=area.project_id,
        area_id=area.id,
        before_asset_id=body.before_asset_id,
        after_asset_id=body.after_asset_id,
        sar_before_asset_id=body.sar_before_asset_id,
        sar_after_asset_id=body.sar_after_asset_id,
        config=cfg,
        config_hash=config_hash(cfg),
        created_by=ctx.user.id,
    )
    db.add(an)
    db.flush()
    j = enqueue(db, ctx, "analysis", {"analysis_id": str(an.id)}, area.project_id)
    an.job_id = j.id
    audit(
        db,
        "analysis.create",
        org_id=ctx.org_id,
        user_id=ctx.user.id,
        resource_type="analysis",
        resource_id=str(an.id),
        ip=client_ip(request),
    )
    db.commit()
    return analysis_json(an)


@router.get("/analyses")
def list_analyses(
    project_id: uuid.UUID | None = None,
    area_id: uuid.UUID | None = None,
    ctx: OrgContext = Depends(require("read")),
    db: Session = Depends(get_db),
):
    q = select(Analysis).where(Analysis.org_id == ctx.org_id)
    if project_id:
        q = q.where(Analysis.project_id == project_id)
    if area_id:
        q = q.where(Analysis.area_id == area_id)
    return [analysis_json(a) for a in db.execute(q.order_by(Analysis.created_at.desc()).limit(200)).scalars()]


@router.get("/analyses/{analysis_id}")
def get_analysis(analysis_id: uuid.UUID, ctx: OrgContext = Depends(require("read")), db: Session = Depends(get_db)):
    a = get_owned(db, Analysis, analysis_id, ctx)
    return {**analysis_json(a), "provenance": a.provenance}


@router.get("/analyses/{analysis_id}/observations.geojson")
def analysis_geojson(analysis_id: uuid.UUID, ctx: OrgContext = Depends(require("read")), db: Session = Depends(get_db)):
    a = get_owned(db, Analysis, analysis_id, ctx)
    obs = db.execute(select(ChangeObservation).where(ChangeObservation.analysis_id == a.id)).scalars().all()
    feats = []
    for o in obs:
        d = obs_json(o)
        g = d.pop("geometry")
        props = {
            k: d[k]
            for k in (
                "id",
                "ref",
                "category",
                "area_m2",
                "model_confidence",
                "evidence_quality",
                "evidence_level",
                "system_assessment",
                "review_status",
                "epistemic_uncertainty",
            )
        }
        feats.append({"type": "Feature", "geometry": g, "properties": props})
    return {"type": "FeatureCollection", "features": feats}


@router.get("/analyses/{analysis_id}/layers/{name}.png")
def analysis_layer(
    analysis_id: uuid.UUID, name: str, ctx: OrgContext = Depends(require("read")), db: Session = Depends(get_db)
):
    a = get_owned(db, Analysis, analysis_id, ctx)
    if name not in (a.artifacts or {}):
        raise HTTPException(404, "layer not available")
    arr, _, _ = read_grid_tiff(get_storage().path_for(a.artifacts[name]["uri"]))
    x = arr[0]
    if name == "epistemic_uncertainty":
        png = heat_png(x, 0, max(float(np.nanpercentile(x, 99.5)), 1e-3), 0.1, "viridis")
    else:
        png = heat_png(x, 0, 1, 0.15, "magma")
    return Response(png, media_type="image/png", headers={"Cache-Control": "private, max-age=600"})


obs_router = APIRouter(prefix="/api/observations", tags=["observations"])


@obs_router.get("")
def list_observations(
    project_id: uuid.UUID | None = None,
    area_id: uuid.UUID | None = None,
    analysis_id: uuid.UUID | None = None,
    review_status: ReviewStatus | None = None,
    assessment: SystemAssessment | None = None,
    evidence_level: EvidenceLevel | None = None,
    category: str | None = Query(None, max_length=50),
    min_confidence: float | None = Query(None, ge=0, le=1),
    bbox: str | None = Query(None, description="minlon,minlat,maxlon,maxlat"),
    limit: int = Query(200, ge=1, le=2000),
    geometry: bool = True,
    ctx: OrgContext = Depends(require("read")),
    db: Session = Depends(get_db),
):
    q = select(ChangeObservation).where(ChangeObservation.org_id == ctx.org_id)
    for col, val in (
        (ChangeObservation.project_id, project_id),
        (ChangeObservation.area_id, area_id),
        (ChangeObservation.analysis_id, analysis_id),
        (ChangeObservation.review_status, review_status),
        (ChangeObservation.system_assessment, assessment),
        (ChangeObservation.evidence_level, evidence_level),
        (ChangeObservation.category, category),
    ):
        if val is not None:
            q = q.where(col == val)
    if min_confidence is not None:
        q = q.where(ChangeObservation.model_confidence >= min_confidence)
    if bbox:
        try:
            x0, y0, x1, y1 = (float(v) for v in bbox.split(","))
        except ValueError:
            raise HTTPException(422, "bbox must be 4 comma-separated numbers") from None
        q = q.where(func.ST_Intersects(ChangeObservation.geom, func.ST_MakeEnvelope(x0, y0, x1, y1, 4326)))
    rows = db.execute(q.order_by(ChangeObservation.model_confidence.desc()).limit(limit)).scalars().all()
    return [obs_json(o, geometry) for o in rows]


@obs_router.get("/{obs_id}")
def get_observation(obs_id: uuid.UUID, ctx: OrgContext = Depends(require("read")), db: Session = Depends(get_db)):
    o = get_owned(db, ChangeObservation, obs_id, ctx)
    hist = (
        db.execute(
            select(VerificationRecord)
            .where(VerificationRecord.observation_id == o.id)
            .order_by(VerificationRecord.created_at)
        )
        .scalars()
        .all()
    )
    an = db.get(Analysis, o.analysis_id)
    return {
        **obs_json(o),
        "review_history": [
            {
                "decision": h.decision.value,
                "previous": h.previous_status.value,
                "comment": h.comment,
                "reviewer_id": str(h.reviewer_id),
                "at": h.created_at.isoformat(),
            }
            for h in hist
        ],
        "provenance": {
            "model": an.provenance.get("model"),
            "inputs": an.provenance.get("inputs"),
            "code_version": an.provenance.get("code_version"),
            "config_hash": an.config_hash,
            "verifier": an.provenance.get("verifier"),
            "policy": an.provenance.get("policy"),
        },
    }


@obs_router.post("/{obs_id}/review")
def review(
    obs_id: uuid.UUID,
    body: ReviewIn,
    request: Request,
    ctx: OrgContext = Depends(require("review")),
    db: Session = Depends(get_db),
):
    o = get_owned(db, ChangeObservation, obs_id, ctx)
    prev = o.review_status
    new = ReviewStatus(body.decision)
    if body.decision in ("rejected", "inconclusive") and not body.comment.strip():
        raise HTTPException(422, "a comment is required when rejecting or marking inconclusive")
    db.add(
        VerificationRecord(
            org_id=ctx.org_id,
            observation_id=o.id,
            reviewer_id=ctx.user.id,
            previous_status=prev,
            decision=new,
            comment=body.comment,
        )
    )
    o.review_status = new
    audit(
        db,
        "observation.review",
        org_id=ctx.org_id,
        user_id=ctx.user.id,
        resource_type="observation",
        resource_id=str(o.id),
        details={"from": prev.value, "to": new.value},
        ip=client_ip(request),
    )
    db.commit()
    return obs_json(o, geometry=False)


events_router = APIRouter(prefix="/api/areas", tags=["temporal"])


@events_router.get("/{area_id}/events")
def area_events(area_id: uuid.UUID, ctx: OrgContext = Depends(require("read")), db: Session = Depends(get_db)):
    area = get_owned(db, Area, area_id, ctx)
    rows = db.execute(
        select(TemporalEvent).where(TemporalEvent.area_id == area.id).order_by(TemporalEvent.first_seen)
    ).scalars()
    return [
        {
            "id": str(e.id),
            "observation_id": str(e.observation_id) if e.observation_id else None,
            "event_type": e.event_type,
            "status": e.status,
            "first_seen": e.first_seen.isoformat(),
            "last_checked": e.last_checked.isoformat() if e.last_checked else None,
            "details": e.details,
        }
        for e in rows
    ]
