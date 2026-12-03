from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from module4.schemas import GapAnalysisResult, SkillEvidence
from module5.schemas import AssessmentSession
from RAG_module7.schemas import UserMemory


client = TestClient(
    app,
    headers={"X-API-Key": "test-api-key"},
)


def test_gap_saves_career_and_current_skills(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")

    analysis = GapAnalysisResult(
        cv_id=99992,
        job_title="Data Scientist",
        matched_skills=["Python"],
        skill_evidence=[
            SkillEvidence(skill="Python", key="python"),
            SkillEvidence(skill="SQL", key="sql"),
    ],
    )

    with (
        patch(
            "module4.gap_agent.analyze_job_gap",
            return_value=analysis,
        ),
        patch(
            "app.main.retrieve_memory",
            return_value=None,
        ),
        patch("app.main.save_memory") as save_memory,
        patch("app.main.add_memory_event") as add_event,
        patch(
            "app.main.collect_assessment_targets",
            return_value=[],
        ),
        patch(
            "app.main.start_session",
            return_value=AssessmentSession(cv_id=99992),
        ),
        patch("app.main.next_question", return_value=None),
        patch("app.main.save_flow") as save_flow,
    ):
        response = client.post(
            "/gap",
            json={
                "cv_id": 99992,
                "job_description": (
                    "We need a Data Scientist with Python, SQL, "
                    "statistics and machine learning experience."
                ),
            },
        )

    assert response.status_code == 200, response.text
    save_flow.assert_called_once()

    saved_memory = save_memory.call_args.args[0]

    assert saved_memory.cv_id == 99992
    assert saved_memory.target_career == "Data Scientist"
    assert saved_memory.current_skills == ["Python", "SQL"]

    event = add_event.call_args.args[0]
    assert event.event_type == "career_selected"