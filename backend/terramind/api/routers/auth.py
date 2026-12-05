from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ...config import get_settings
from ...db.models import Membership, Organisation, Role, User
from ...db.session import get_db
from ...security.audit import audit
from ...security.passwords import hash_password, password_problems, verify_password
from ...security.tokens import create_access_token
from ..deps import OrgContext, client_ip, current_user, require
from ..schemas import LoginIn, MemberIn, MembershipOut, MeOut, RegisterIn, TokenOut

router = APIRouter(prefix="/api/auth", tags=["auth"])
LOCK_AFTER = 5
LOCK_MINUTES = 15


def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:60] or "org"
    return f"{s}-{uuid.uuid4().hex[:6]}"


@router.post("/register", response_model=TokenOut, status_code=201)
def register(body: RegisterIn, request: Request, db: Session = Depends(get_db)):
    s = get_settings()
    if not s.allow_registration:
        raise HTTPException(403, "self-registration is disabled")
    probs = password_problems(body.password)
    if probs:
        raise HTTPException(422, f"password {'; '.join(probs)}")
    email = body.email.lower()
    if db.execute(select(User).where(func.lower(User.email) == email)).scalar():
        raise HTTPException(409, "an account with this email already exists")
    org = Organisation(name=body.organisation_name, slug=_slug(body.organisation_name))
    user = User(email=email, full_name=body.full_name, password_hash=hash_password(body.password))
    db.add_all([org, user])
    db.flush()
    db.add(Membership(user_id=user.id, org_id=org.id, role=Role.admin))
    audit(
        db,
        "auth.register",
        org_id=org.id,
        user_id=user.id,
        resource_type="user",
        resource_id=str(user.id),
        ip=client_ip(request),
    )
    db.commit()
    return TokenOut(access_token=create_access_token(user.id), expires_in=s.access_token_minutes * 60)


@router.post("/login", response_model=TokenOut)
def login(body: LoginIn, request: Request, db: Session = Depends(get_db)):
    s = get_settings()
    user = db.execute(select(User).where(func.lower(User.email) == body.email.lower())).scalar()
    now = datetime.now(UTC)
    if user and user.locked_until and user.locked_until > now:
        verify_password(body.password, None)  # equalise timing
        raise HTTPException(429, "account temporarily locked after repeated failed logins")
    ok = verify_password(body.password, user.password_hash if user else None)
    if not ok or not user or not user.is_active:
        if user:
            user.failed_logins += 1
            if user.failed_logins >= LOCK_AFTER:
                user.locked_until = now + timedelta(minutes=LOCK_MINUTES)
                user.failed_logins = 0
            audit(db, "auth.login_failed", user_id=user.id, ip=client_ip(request))
            db.commit()
        raise HTTPException(401, "invalid email or password")
    user.failed_logins = 0
    user.locked_until = None
    audit(db, "auth.login", user_id=user.id, ip=client_ip(request))
    db.commit()
    return TokenOut(access_token=create_access_token(user.id), expires_in=s.access_token_minutes * 60)


@router.get("/me", response_model=MeOut)
def me(user: User = Depends(current_user), db: Session = Depends(get_db)):
    rows = db.execute(
        select(Membership, Organisation)
        .join(Organisation, Organisation.id == Membership.org_id)
        .where(Membership.user_id == user.id)
    ).all()
    return MeOut(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        memberships=[MembershipOut(org_id=o.id, org_name=o.name, role=m.role.value) for m, o in rows],
    )


@router.get("/members")
def list_members(ctx: OrgContext = Depends(require("read")), db: Session = Depends(get_db)):
    rows = db.execute(
        select(Membership, User).join(User, User.id == Membership.user_id).where(Membership.org_id == ctx.org_id)
    ).all()
    return [{"user_id": str(u.id), "email": u.email, "full_name": u.full_name, "role": m.role.value} for m, u in rows]


@router.post("/members", status_code=201)
def add_member(
    body: MemberIn, request: Request, ctx: OrgContext = Depends(require("admin")), db: Session = Depends(get_db)
):
    email = body.email.lower()
    user = db.execute(select(User).where(func.lower(User.email) == email)).scalar()
    if user is None:
        if not body.password:
            raise HTTPException(422, "password is required to create a new user")
        probs = password_problems(body.password)
        if probs:
            raise HTTPException(422, f"password {'; '.join(probs)}")
        user = User(email=email, full_name=body.full_name, password_hash=hash_password(body.password))
        db.add(user)
        db.flush()
    existing = db.execute(
        select(Membership).where(Membership.user_id == user.id, Membership.org_id == ctx.org_id)
    ).scalar()
    if existing:
        existing.role = Role(body.role)
    else:
        db.add(Membership(user_id=user.id, org_id=ctx.org_id, role=Role(body.role)))
    audit(
        db,
        "org.member_set",
        org_id=ctx.org_id,
        user_id=ctx.user.id,
        resource_type="user",
        resource_id=str(user.id),
        details={"role": body.role},
        ip=client_ip(request),
    )
    db.commit()
    return {"user_id": str(user.id), "email": user.email, "role": body.role}
