from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from ...config import get_settings
from ...db.models import (
    Analysis,
    Area,
    ChangeObservation,
    ImageryAsset,
    JobStatus,
    ModelVersion,
    ProcessingJob,
    Project,
    ReviewStatus,
    SystemAssessment,
)
from ...db.session import get_db
from ...security.audit import verify_chain
from ..deps import OrgContext, require

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health")
def health(db: Session = Depends(get_db)):
    db.execute(text("SELECT 1"))
    pg = db.execute(text("SELECT postgis_lib_version()")).scalar()
    return {"status": "ok", "postgis": pg}


@router.get("/dashboard")
def dashboard(ctx: OrgContext = Depends(require("read")), db: Session = Depends(get_db)):
    org = ctx.org_id

    def count(model, *conds):
        return db.execute(select(func.count()).select_from(model).where(model.org_id == org, *conds)).scalar()

    by_assess = dict(
        db.execute(
            select(ChangeObservation.system_assessment, func.count())
            .where(ChangeObservation.org_id == org)
            .group_by(ChangeObservation.system_assessment)
        ).all()
    )
    by_review = dict(
        db.execute(
            select(ChangeObservation.review_status, func.count())
            .where(ChangeObservation.org_id == org)
            .group_by(ChangeObservation.review_status)
        ).all()
    )
    by_level = dict(
        db.execute(
            select(ChangeObservation.evidence_level, func.count())
            .where(ChangeObservation.org_id == org)
            .group_by(ChangeObservation.evidence_level)
        ).all()
    )
    sensors = db.execute(
        select(
            ImageryAsset.sensor,
            func.count(),
            func.avg(ImageryAsset.clear_fraction),
            func.min(ImageryAsset.acquired_at),
            func.max(ImageryAsset.acquired_at),
        )
        .where(ImageryAsset.org_id == org)
        .group_by(ImageryAsset.sensor)
    ).all()
    jobs = (
        db.execute(
            select(ProcessingJob).where(ProcessingJob.org_id == org).order_by(ProcessingJob.created_at.desc()).limit(8)
        )
        .scalars()
        .all()
    )
    recent = (
        db.execute(
            select(ChangeObservation)
            .where(ChangeObservation.org_id == org)
            .order_by(ChangeObservation.created_at.desc(), ChangeObservation.model_confidence.desc())
            .limit(8)
        )
        .scalars()
        .all()
    )
    return {
        "counts": {
            "projects": count(Project),
            "areas": count(Area),
            "assets": count(ImageryAsset),
            "analyses": count(Analysis),
            "observations": count(ChangeObservation),
            "pending_review": count(ChangeObservation, ChangeObservation.review_status == ReviewStatus.pending),
            "jobs_running": count(ProcessingJob, ProcessingJob.status.in_([JobStatus.queued, JobStatus.running])),
            "jobs_failed": count(ProcessingJob, ProcessingJob.status == JobStatus.failed),
        },
        "assessment": {k.value: v for k, v in by_assess.items()},
        "review": {k.value: v for k, v in by_review.items()},
        "evidence_level": {k.value: v for k, v in by_level.items()},
        "imagery": [
            {
                "sensor": s,
                "assets": n,
                "mean_clear_fraction": round(float(c or 0), 3),
                "first": f.isoformat() if f else None,
                "last": la.isoformat() if la else None,
            }
            for s, n, c, f, la in sensors
        ],
        "recent_jobs": [
            {
                "id": str(j.id),
                "kind": j.kind,
                "status": j.status.value,
                "progress": j.progress,
                "message": j.message,
                "error": j.error,
                "created_at": j.created_at.isoformat(),
            }
            for j in jobs
        ],
        "recent_observations": [
            {
                "id": str(o.id),
                "ref": o.ref,
                "category": o.category,
                "model_confidence": o.model_confidence,
                "evidence_level": o.evidence_level.value,
                "system_assessment": o.system_assessment.value,
                "review_status": o.review_status.value,
                "after_date": o.after_date.isoformat(),
            }
            for o in recent
        ],
        "abstention_rate": (by_assess.get(SystemAssessment.insufficient_evidence, 0) / max(sum(by_assess.values()), 1)),
    }


@router.get("/models")
def models(ctx: OrgContext = Depends(require("read")), db: Session = Depends(get_db)):
    """Model health: deployed versions with their recorded benchmark metrics and limitations."""
    import json

    s = get_settings()
    out = {"change_model": None, "verifier": None, "registered_versions": []}
    card = s.models_dir / s.change_model / "card.json"
    if card.exists():
        c = json.loads(card.read_text())
        out["change_model"] = {
            k: c.get(k)
            for k in (
                "name",
                "arch",
                "bands",
                "temperature",
                "bias",
                "params_per_member",
                "limitations",
                "test_metrics",
            )
        }
        out["change_model"]["members"] = len(c.get("members", []))
    v = s.models_dir / s.verifier_model / "verifier.json"
    if v.exists():
        vj = json.loads(v.read_text())
        out["verifier"] = {"features": vj["features"], "meta": vj.get("meta", {})}
    for mv in db.execute(select(ModelVersion).order_by(ModelVersion.created_at.desc())).scalars():
        out["registered_versions"].append(
            {"name": mv.name, "version_id": mv.version_id, "kind": mv.kind, "created_at": mv.created_at.isoformat()}
        )
    return out


@router.get("/audit/verify")
def audit_verify(ctx: OrgContext = Depends(require("admin")), db: Session = Depends(get_db)):
    ok, bad = verify_chain(db)
    return {"chain_intact": ok, "first_bad_id": bad}
