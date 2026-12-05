"""Hash-chained audit log writer and verifier."""

from __future__ import annotations

import hashlib
import json
import uuid

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from ..db.models import AuditLog, utcnow


def _row_digest(prev_hash: str, org_id, user_id, action, rtype, rid, details, ts) -> str:
    payload = json.dumps(
        [prev_hash, str(org_id or ""), str(user_id or ""), action, rtype, rid, details, ts.isoformat()],
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def audit(
    db: Session,
    action: str,
    *,
    org_id: uuid.UUID | None = None,
    user_id: uuid.UUID | None = None,
    resource_type: str = "",
    resource_id: str = "",
    details: dict | None = None,
    ip: str = "",
) -> AuditLog:
    """Append an audit record. Serialised with an advisory lock so the hash chain is linear."""
    db.execute(text("SELECT pg_advisory_xact_lock(724001)"))
    prev = db.execute(select(AuditLog.row_hash).order_by(AuditLog.id.desc()).limit(1)).scalar()
    ts = utcnow()
    details = details or {}
    row = AuditLog(
        org_id=org_id,
        user_id=user_id,
        action=action,
        resource_type=resource_type,
        resource_id=str(resource_id),
        details=details,
        ip=ip,
        prev_hash=prev or "",
        created_at=ts,
    )
    row.row_hash = _row_digest(row.prev_hash, org_id, user_id, action, resource_type, str(resource_id), details, ts)
    db.add(row)
    return row


def verify_chain(db: Session) -> tuple[bool, int | None]:
    """Recompute the chain. Returns (ok, first_bad_id)."""
    prev = ""
    for r in db.execute(select(AuditLog).order_by(AuditLog.id)).scalars():
        exp = _row_digest(prev, r.org_id, r.user_id, r.action, r.resource_type, r.resource_id, r.details, r.created_at)
        if r.prev_hash != prev or r.row_hash != exp:
            return False, r.id
        prev = r.row_hash
    return True, None
