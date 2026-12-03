from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import Flow, app
from module4.schemas import GapAnalysisResult, GapStatus
from module5.schemas import AssessmentSession, ConceptResult
from module6.schemas import Phase, Roadmap, RoadmapItem

client = TestClient(app, headers={"X-API-Key": "test-api-key"})


def make_roadmap(version=1):
    item = RoadmapItem(skill="SQL", key="sql", reason="x", target_level="intermediate")
    phase = Phase(order=1, title="p", items=[item], est_hours=10,
                  start_week=1, end_week=2, checkpoint="c")
    return Roadmap(cv_id=7, target_career="Data Analyst", version=version, phases=[phase])


def test_reassess_without_roadmap_returns_404(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")

    with patch("app.main.get_latest_roadmap", return_value=None):
        response = client.post("/roadmaps/7/reassess")

    assert response.status_code == 404


def test_reassess_starts_a_flow_on_roadmap_skills(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")

    with (
        patch("app.main.get_latest_roadmap", return_value=make_roadmap()),
        patch("app.main.start_session",
              return_value=AssessmentSession(cv_id=7, queue=["sql"])) as start,
        patch("app.main.next_question", return_value=None),
        patch("app.main.save_flow") as save_flow,
    ):
        response = client.post("/roadmaps/7/reassess")

    assert response.status_code == 200, response.text
    assert "flow_id" in response.json()
    assert start.call_args.args[0] == ["sql"]
    save_flow.assert_called_once()


def test_apply_reassessment_builds_a_new_version(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")

    session = AssessmentSession(
        cv_id=7,
        results={"sql": ConceptResult(concept_id="sql", concept_name="SQL",
                                      asked=2, correct=2, status=GapStatus.REJECTED)},
        finished=True,
    )
    flow = Flow(cv_id=7, analysis=GapAnalysisResult(cv_id=7), session=session,
                kind="reassessment")

    with (
        patch("app.main.get_flow_data", return_value=flow.model_dump(mode="json")),
        patch("app.main.get_latest_roadmap", return_value=make_roadmap()),
        patch("app.main.replan", return_value=make_roadmap(version=2)) as replan,
        patch("app.main.save_roadmap") as save_roadmap,
        patch("app.main.add_memory_event") as add_event,
    ):
        response = client.post("/roadmaps/7/reassess/abc/apply")

    assert response.status_code == 200, response.text
    assert response.json()["version"] == 2
    assert [u.skill for u in replan.call_args.args[1].skill_updates] == ["sql"]
    save_roadmap.assert_called_once()
    assert add_event.call_args.args[0].event_type == "roadmap_updated"


def apply(flow):
    with patch("app.main.get_flow_data", return_value=flow.model_dump(mode="json")):
        return client.post("/roadmaps/7/reassess/abc/apply")


def test_apply_unfinished_reassessment_is_rejected(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")

    session = AssessmentSession(
        cv_id=7,
        queue=["sql"],
        results={"sql": ConceptResult(concept_id="sql", concept_name="SQL", asked=1, correct=1)},
    )
    flow = Flow(cv_id=7, analysis=GapAnalysisResult(cv_id=7), session=session,
                kind="reassessment")

    response = apply(flow)

    assert response.status_code == 409
    assert "Finish" in response.json()["detail"]


def test_apply_with_a_normal_gap_flow_is_rejected(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")

    flow = Flow(cv_id=7, analysis=GapAnalysisResult(cv_id=7),
                session=AssessmentSession(cv_id=7, finished=True))

    response = apply(flow)

    assert response.status_code == 409
    assert "not a reassessment" in response.json()["detail"]


def test_apply_without_decided_results_is_rejected(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")

    flow = Flow(cv_id=7, analysis=GapAnalysisResult(cv_id=7),
                session=AssessmentSession(cv_id=7, finished=True), kind="reassessment")

    response = apply(flow)

    assert response.status_code == 409
    assert "confirmed result" in response.json()["detail"]