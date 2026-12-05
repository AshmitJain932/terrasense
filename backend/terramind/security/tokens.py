"""JWT access tokens (HS256). Tokens carry only the user id; roles are always re-read from the database."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import jwt

from ..config import get_settings

ALGO = "HS256"
AUDIENCE = "terramind-api"
ISSUER = "terramind"


def create_access_token(user_id: uuid.UUID, minutes: int | None = None) -> str:
    s = get_settings()
    now = datetime.now(UTC)
    payload = {
        "sub": str(user_id),
        "iat": now,
        "nbf": now,
        "exp": now + timedelta(minutes=minutes or s.access_token_minutes),
        "aud": AUDIENCE,
        "iss": ISSUER,
        "jti": uuid.uuid4().hex,
    }
    return jwt.encode(payload, s.secret_key, algorithm=ALGO)


def decode_access_token(token: str) -> uuid.UUID:
    s = get_settings()
    data = jwt.decode(
        token,
        s.secret_key,
        algorithms=[ALGO],
        audience=AUDIENCE,
        issuer=ISSUER,
        options={"require": ["exp", "sub", "aud", "iss"]},
    )
    return uuid.UUID(data["sub"])
