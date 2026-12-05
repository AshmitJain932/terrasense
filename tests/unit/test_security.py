import time

import jwt
import pytest

from terramind.security.passwords import hash_password, password_problems, verify_password
from terramind.security.ratelimit import RateLimiter
from terramind.security.tokens import create_access_token, decode_access_token


def test_password_hash_roundtrip():
    h = hash_password("Correct-Horse-9-battery")
    assert h.startswith("$argon2id$")
    assert verify_password("Correct-Horse-9-battery", h)
    assert not verify_password("wrong", h)
    assert not verify_password("anything", None)  # unknown user path still runs a verification


@pytest.mark.parametrize("pw,ok", [("short1A!", False), ("alllowercaseletters", False), ("Long-enough-1", True)])
def test_password_policy(pw, ok):
    assert (password_problems(pw) == []) is ok


def test_token_roundtrip_and_tamper():
    import uuid
    uid = uuid.uuid4()
    tok = create_access_token(uid)
    assert decode_access_token(tok) == uid
    with pytest.raises(jwt.PyJWTError):
        decode_access_token(tok[:-2] + ("AA" if tok[-2:] != "AA" else "BB"))
    forged = jwt.encode({"sub": str(uid), "exp": time.time() + 60, "aud": "terramind-api", "iss": "terramind"},
                        "a-different-secret-key-that-is-long-enough", algorithm="HS256")
    with pytest.raises(jwt.PyJWTError):
        decode_access_token(forged)
    none_alg = jwt.encode({"sub": str(uid), "exp": time.time() + 60, "aud": "terramind-api", "iss": "terramind"},
                          None, algorithm="none")
    with pytest.raises(jwt.PyJWTError):
        decode_access_token(none_alg)


def test_expired_token():
    import uuid
    tok = create_access_token(uuid.uuid4(), minutes=-1)
    with pytest.raises(jwt.ExpiredSignatureError):
        decode_access_token(tok)


def test_rate_limiter_window():
    rl = RateLimiter()
    assert all(rl.allow("k", 3, 60)[0] for _ in range(3))
    ok, retry = rl.allow("k", 3, 60)
    assert not ok and retry > 0
    assert rl.allow("other", 3, 60)[0]
