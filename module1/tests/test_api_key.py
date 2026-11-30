"""The API key middleware, tested without a database."""

from fastapi.testclient import TestClient

from module1.api import app

# Not used as a context manager, so the startup (database) code never runs.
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