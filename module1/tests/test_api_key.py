"""The API key middleware, tested without a database."""

from fastapi.testclient import TestClient
from module1.api import app

client = TestClient(app)

def test_request_without_key_is_rejected(monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    assert client.get("/cv").status_code == 401


def test_request_with_wrong_key_is_rejected(monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    assert client.get("/cv", headers={"X-API-Key": "wrong"}).status_code == 401


def test_health_is_public(monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    assert client.get("/health").status_code == 200


def test_missing_server_key_rejects_everything(monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("AUTH_DISABLED", raising=False)
    assert client.get("/cv").status_code == 401


def test_non_ascii_key_does_not_crash(monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    response = client.get("/cv", headers={"X-API-Key": "clé".encode("latin-1")})
    assert response.status_code == 401