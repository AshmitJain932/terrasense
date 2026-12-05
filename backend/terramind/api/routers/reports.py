from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from ...db.models import Analysis, JobStatus, Report
from ...db.session import get_db
from ...security.audit import audit
from ...storage import get_storage, sha256_path
from ..deps import OrgContext, client_ip, get_owned, require
from ..schemas import JobOut, ReportIn
from .imagery import enqueue

router = APIRouter(prefix="/api/reports", tags=["reports"])


@router.post("", response_model=JobOut, status_code=202)
def create_report(
    body: ReportIn, request: Request, ctx: OrgContext = Depends(require("analyse")), db: Session = Depends(get_db)
):
    an = get_owned(db, Analysis, body.analysis_id, ctx)
    if an.status != JobStatus.succeeded:
        raise HTTPException(409, "analysis has not finished successfully")
    j = enqueue(db, ctx, "report", {"analysis_id": str(an.id), "title": body.title}, an.project_id)
    audit(
        db,
        "report.requested",
        org_id=ctx.org_id,
        user_id=ctx.user.id,
        resource_type="analysis",
        resource_id=str(an.id),
        ip=client_ip(request),
    )
    db.commit()
    return j


@router.get("")
def list_reports(
    project_id: uuid.UUID | None = None, ctx: OrgContext = Depends(require("read")), db: Session = Depends(get_db)
):
    q = select(Report).where(Report.org_id == ctx.org_id)
    if project_id:
        q = q.where(Report.project_id == project_id)
    return [
        {
            "id": str(r.id),
            "title": r.title,
            "analysis_id": str(r.analysis_id) if r.analysis_id else None,
            "project_id": str(r.project_id),
            "sha256": r.sha256,
            "created_at": r.created_at.isoformat(),
        }
        for r in db.execute(q.order_by(Report.created_at.desc())).scalars()
    ]


@router.get("/{report_id}/download")
def download(report_id: uuid.UUID, ctx: OrgContext = Depends(require("read")), db: Session = Depends(get_db)):
    r = get_owned(db, Report, report_id, ctx)
    p = get_storage().path_for(r.storage_uri)
    if not p.exists() or sha256_path(p) != r.sha256:
        raise HTTPException(410, "report file missing or failed integrity check")
    return FileResponse(p, media_type="application/pdf", filename=f"terramind-report-{r.id}.pdf")
