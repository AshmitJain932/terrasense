"""Password hashing (Argon2id) and password policy."""

from __future__ import annotations

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

_ph = PasswordHasher()  # argon2id, library defaults (RFC 9106 recommended parameters)
_DUMMY = _ph.hash("timing-equaliser-not-a-real-password")


def hash_password(pw: str) -> str:
    return _ph.hash(pw)


def verify_password(pw: str, hashed: str | None) -> bool:
    """Constant-ish time: always run one Argon2 verification, even for unknown users."""
    try:
        return _ph.verify(hashed or _DUMMY, pw) and hashed is not None
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def password_problems(pw: str) -> list[str]:
    problems = []
    if len(pw) < 12:
        problems.append("must be at least 12 characters")
    if len(pw) > 256:
        problems.append("must be at most 256 characters")
    classes = sum(
        [
            any(c.islower() for c in pw),
            any(c.isupper() for c in pw),
            any(c.isdigit() for c in pw),
            any(not c.isalnum() for c in pw),
        ]
    )
    if classes < 3:
        problems.append("must contain at least 3 of: lowercase, uppercase, digit, symbol")
    return problems
