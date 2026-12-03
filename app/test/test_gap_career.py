from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from module2.schemas import CareerSchema
from module4.schemas import GapAnalysisResult

client = TestClient(app, headers={"X-API-Key": "test-api-key"})

CAREER = CareerSchema(career_id="ds-1", title="data scientist", required_skills=["SQL"])


def test_unknown_career_returns_404(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")

    with patch("app.main.careers_by_id", return_value={"ds-1": CAREER}):
        response = client.post("/gap/career", json={"cv_id": 1, "career_id": "nope"})

    assert response.status_code == 404


def test_career_gap_starts_a_flow(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")
    analysis = GapAnalysisResult(cv_id=1, job_title="data scientist")

    with (
        patch("app.main.careers_by_id", return_value={"ds-1": CAREER}),
        patch("module2.career_discovery_agent.is_assessment_supported", return_value=True),
        patch("module4.gap_agent.analyze_career_gap", return_value=analysis) as analyze,
        patch("app.main.start_flow", return_value={"flow_id": "x"}) as start,
    ):
        response = client.post("/gap/career", json={"cv_id": 1, "career_id": "ds-1"})

    assert response.status_code == 200, response.text
    assert response.json() == {"flow_id": "x"}
    analyze.assert_called_once_with(1, CAREER)
    start.assert_called_once_with(1, analysis)


def test_unsupported_career_returns_409(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")

    with (
        patch("app.main.careers_by_id", return_value={"ds-1": CAREER}),
        patch("module2.career_discovery_agent.is_assessment_supported", return_value=False),
        patch("module4.gap_agent.analyze_career_gap") as analyze,
    ):
        response = client.post("/gap/career", json={"cv_id": 1, "career_id": "ds-1"})

    assert response.status_code == 409
    analyze.assert_not_called()