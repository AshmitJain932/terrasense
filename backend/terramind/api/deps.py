"""Request dependencies: DB session, authentication, organisation context and role checks."""
from __future__ import annotations

import uuid
from dataclasses import dataclass

import jwt
from fastapi import Depends, Header, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db.models import Membership, Role, User
from ..db.session import get_db
from ..security.tokens import decode_access_token

bearer = HTTPBearer(auto_error=False)

ROLE_RANK = {Role.viewer: 0, Role.reviewer: 1, Role.analyst: 2, Role.admin: 3}
# Capabilities are explicit; reviewer and analyst are different jobs, not a strict hierarchy.
CAPABILITIES = {
    "read": {Role.viewer, Role.reviewer, Role.analyst, Role.admin},
    "review": {Role.reviewer, Role.admin},
    "analyse": {Role.analyst, Role.admin},
    "admin": {Role.admin},
}


def client_ip(request: Request) -> str:
    return request.client.host if request.client else ""


def current_user(creds: HTTPAuthorizationCredentials | None = Depends(bearer), db: Session = Depends(get_db)) -> User:
    if creds is None or creds.scheme.lower() != "bearer":
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "not authenticated", headers={"WWW-Authenticate": "Bearer"})
    try:
        uid = decode_access_token(creds.credentials)
    except (jwt.PyJWTError, ValueError):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or expired token",
                            headers={"WWW-Authenticate": "Bearer"}) from None
    user = db.get(User, uid)
    if user is None or not user.is_active:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "user inactive or not found")
    return user


@dataclass
class OrgContext:
    user: User
    org_id: uuid.UUID
    role: Role

    def can(self, capability: str) -> bool:
        return self.role in CAPABILITIES[capability]


def org_context(x_org_id: str | None = Header(default=None), user: User = Depends(current_user),
                db: Session = Depends(get_db)) -> OrgContext:
    q = select(Membership).where(Membership.user_id == user.id)
    if x_org_id:
        try:
            oid = uuid.UUID(x_org_id)
        except ValueError:
            raise HTTPException(400, "malformed X-Org-Id") from None
        q = q.where(Membership.org_id == oid)
    m = db.execute(q.order_by(Membership.org_id)).scalars().first()
    if m is None:
        # Same response whether the org does not exist or the user is not a member (no tenant enumeration).
        raise HTTPException(status.HTTP_403_FORBIDDEN, "no access to this organisation")
    return OrgContext(user, m.org_id, m.role)


def require(capability: str):
    def dep(ctx: OrgContext = Depends(org_context)) -> OrgContext:
        if not ctx.can(capability):
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"role '{ctx.role.value}' lacks '{capability}' permission")
        return ctx
    return dep


def get_owned(db: Session, model, obj_id: uuid.UUID, ctx: OrgContext):
    """Fetch a tenant-owned row or 404 (also 404 for other tenants' rows: no existence leak)."""
    obj = db.get(model, obj_id)
    if obj is None or getattr(obj, "org_id", None) != ctx.org_id:
        raise HTTPException(404, f"{model.__name__} not found")
    return obj
