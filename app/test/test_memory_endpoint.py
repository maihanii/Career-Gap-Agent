from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from RAG_module7.schemas import MemoryEvent, UserMemory

client = TestClient(app, headers={"X-API-Key": "test-api-key"})


def test_memory_returns_profile_memory_and_history(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")
    memory = UserMemory(cv_id=7, target_career="Data Analyst", knowledge_gaps=["Statistics"])
    events = [MemoryEvent(cv_id=7, event_type="career_selected")]

    with (
        patch("app.main.get_memory", return_value=memory),
        patch("app.main.get_memory_history", return_value=events),
    ):
        response = client.get("/memory/7")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["memory"]["target_career"] == "Data Analyst"
    assert [e["event_type"] for e in body["history"]] == ["career_selected"]


def test_unknown_memory_returns_404(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")

    with patch("app.main.get_memory", return_value=None):
        response = client.get("/memory/7")

    assert response.status_code == 404