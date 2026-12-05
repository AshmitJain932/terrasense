from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from ...db.models import Area, Project
from ...db.session import get_db
from ...security.audit import audit
from ...services.assistant import answer
from ..deps import OrgContext, client_ip, get_owned, require
from ..schemas import AssistantIn

router = APIRouter(prefix="/api/assistant", tags=["assistant"])


@router.post("/ask")
def ask(body: AssistantIn, request: Request, ctx: OrgContext = Depends(require("read")), db: Session = Depends(get_db)):
    if body.project_id:
        get_owned(db, Project, body.project_id, ctx)
    if body.area_id:
        get_owned(db, Area, body.area_id, ctx)
    out = answer(db, ctx.org_id, body.question, body.project_id, body.area_id)
    audit(
        db,
        "assistant.ask",
        org_id=ctx.org_id,
        user_id=ctx.user.id,
        details={"mode": out["mode"], "citations": [c["ref"] for c in out["citations"]][:50]},
        ip=client_ip(request),
    )
    db.commit()
    return out
