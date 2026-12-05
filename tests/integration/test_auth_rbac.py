import uuid

from tests.conftest import AOI, register


def test_register_login_me(client):
    h = register(client)
    me = client.get("/api/auth/me", headers=h).json()
    assert me["email"] == "analyst@example.org" and me["memberships"][0]["role"] == "admin"
    r = client.post("/api/auth/login", json={"email": "ANALYST@example.org", "password": "Correct-Horse-9-battery"})
    assert r.status_code == 200 and r.json()["access_token"]


def test_weak_password_and_duplicate_email(client):
    r = client.post("/api/auth/register", json={"email": "x@example.org", "password": "short", "organisation_name": "Org"})
    assert r.status_code == 422
    register(client)
    r = client.post("/api/auth/register", json={"email": "analyst@example.org", "password": "Correct-Horse-9-battery",
                                                "organisation_name": "Other"})
    assert r.status_code == 409


def test_unauthenticated_and_bad_tokens(client):
    assert client.get("/api/projects").status_code == 401
    assert client.get("/api/projects", headers={"Authorization": "Bearer abc.def.ghi"}).status_code == 401
    from terramind.security.tokens import create_access_token
    import jwt
    forged = jwt.encode({"sub": str(uuid.uuid4()), "aud": "terramind-api", "iss": "terramind"}, "wrong-key" * 5,
                        algorithm="HS256")
    assert client.get("/api/projects", headers={"Authorization": f"Bearer {forged}"}).status_code == 401
    unknown_user = create_access_token(uuid.uuid4())
    assert client.get("/api/projects", headers={"Authorization": f"Bearer {unknown_user}"}).status_code == 401


def test_account_lockout(client):
    register(client)
    for _ in range(5):
        r = client.post("/api/auth/login", json={"email": "analyst@example.org", "password": "wrong-password-123"})
        assert r.status_code == 401
    r = client.post("/api/auth/login", json={"email": "analyst@example.org", "password": "Correct-Horse-9-battery"})
    assert r.status_code == 429
    assert "locked" in r.text.lower()


def _member(client, admin_h, email, role):
    r = client.post("/api/auth/members", headers=admin_h,
                    json={"email": email, "role": role, "password": "Member-Pass-77-xyz"})
    assert r.status_code == 201, r.text
    t = client.post("/api/auth/login", json={"email": email, "password": "Member-Pass-77-xyz"}).json()["access_token"]
    return {"Authorization": f"Bearer {t}"}


def test_role_permissions(client):
    admin = register(client)
    viewer = _member(client, admin, "viewer@example.org", "viewer")
    reviewer = _member(client, admin, "reviewer@example.org", "reviewer")
    analyst = _member(client, admin, "an@example.org", "analyst")
    assert client.post("/api/projects", headers=viewer, json={"name": "x"}).status_code == 403
    assert client.post("/api/projects", headers=reviewer, json={"name": "x"}).status_code == 403
    r = client.post("/api/projects", headers=analyst, json={"name": "x"})
    assert r.status_code == 201
    pid = r.json()["id"]
    assert client.get("/api/projects", headers=viewer).status_code == 200
    assert client.delete(f"/api/projects/{pid}", headers=analyst).status_code == 403
    assert client.post("/api/auth/members", headers=analyst, json={"email": "z@example.org", "role": "admin",
                                                                   "password": "Member-Pass-77-xyz"}).status_code == 403
    assert client.get("/api/audit/verify", headers=analyst).status_code == 403
    assert client.get("/api/audit/verify", headers=admin).json()["chain_intact"] is True
    assert client.delete(f"/api/projects/{pid}", headers=admin).status_code == 204


def test_tenant_isolation(client):
    a = register(client, "a@example.org", "Org A")
    b = register(client, "b@example.org", "Org B")
    p = client.post("/api/projects", headers=a, json={"name": "secret"}).json()
    area = client.post(f"/api/projects/{p['id']}/areas", headers=a, json={"name": "s", "geometry": AOI}).json()
    assert client.get(f"/api/projects/{p['id']}", headers=b).status_code == 404
    assert client.get(f"/api/areas/{area['id']}", headers=b).status_code == 404
    assert client.post(f"/api/projects/{p['id']}/areas", headers=b, json={"name": "x", "geometry": AOI}).status_code == 404
    assert client.get("/api/projects", headers=b).json() == []
    assert client.get("/api/observations", headers=b).json() == []
    # asking for another org via header is refused
    org_a = client.get("/api/auth/me", headers=a).json()["memberships"][0]["org_id"]
    assert client.get("/api/projects", headers={**b, "X-Org-Id": org_a}).status_code == 403
    assert client.get("/api/projects", headers={**b, "X-Org-Id": "not-a-uuid"}).status_code == 400


def test_area_validation_via_api(client):
    h = register(client)
    p = client.post("/api/projects", headers=h, json={"name": "x"}).json()
    bad = {"type": "Polygon", "coordinates": [[[0, 0], [1, 1], [1, 0], [0, 1], [0, 0]]]}
    r = client.post(f"/api/projects/{p['id']}/areas", headers=h, json={"name": "bad", "geometry": bad})
    assert r.status_code == 422 and "invalid polygon" in r.text
