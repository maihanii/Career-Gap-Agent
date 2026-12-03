from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import Flow, app
from module4.schemas import GapAnalysisResult
from module5.schemas import AssessmentSession
from module6.schemas import Phase, Roadmap, RoadmapItem
from orchestrator.orchestrator import Agent, Kind, UserState, decide

client = TestClient(app, headers={"X-API-Key": "test-api-key"})


def make_roadmap(version=1, status="todo"):
    item = RoadmapItem(skill="SQL", key="sql", reason="x", target_level="intermediate",
                       status=status)
    phase = Phase(order=1, title="p", items=[item], est_hours=10,
                  start_week=1, end_week=2, checkpoint="c")
    return Roadmap(cv_id=7, target_career="Data Analyst", version=version, phases=[phase])


def test_no_cv_goes_to_profile_agent():
    assert decide(UserState(cv_id=7)).agent == Agent.PROFILE


def test_new_profile_goes_to_career_agent():
    decision = decide(UserState(cv_id=7, has_cv=True))

    assert decision.agent == Agent.CAREER
    assert decision.kind == Kind.AGENT
    assert decision.needs_user_input is False


def test_running_assessment_goes_to_assessment_session():
    decision = decide(UserState(cv_id=7, has_cv=True, flow_id="f1", flow_kind="gap"))

    assert decision.agent == Agent.ASSESSMENT
    assert decision.kind == Kind.SERVICE
    assert decision.endpoint == "/flows/f1/answer"


def test_finished_assessment_goes_to_roadmap_agent():
    decision = decide(UserState(cv_id=7, has_cv=True, flow_id="f1", flow_kind="gap",
                                flow_finished=True))

    assert decision.agent == Agent.ROADMAP
    assert decision.endpoint == "/flows/f1/roadmap"


def test_finished_reassessment_is_applied():
    decision = decide(UserState(cv_id=7, has_cv=True, flow_id="r1", flow_kind="reassessment",
                                flow_finished=True, flow_has_decided_results=True,
                                roadmap_version=1))

    assert decision.agent == Agent.PROGRESS
    assert decision.endpoint == "/roadmaps/7/reassess/r1/apply"


def test_half_done_roadmap_asks_for_reassessment():
    decision = decide(UserState(cv_id=7, has_cv=True, flow_id="f1", flow_kind="gap",
                                flow_finished=True, flow_roadmap_version=1,
                                roadmap_version=1, roadmap_items=1, completion_percent=60))

    assert decision.agent == Agent.PROGRESS
    assert decision.endpoint == "/roadmaps/7/reassess"


def test_early_roadmap_keeps_learning():
    decision = decide(UserState(cv_id=7, has_cv=True, flow_id="f1", flow_kind="gap",
                                flow_finished=True, flow_roadmap_version=1,
                                roadmap_version=1, roadmap_items=1, completion_percent=10, next_item="SQL"))

    assert decision.agent == Agent.PROGRESS
    assert decision.action == "Keep learning: SQL"
    assert decision.method == "PATCH"


def test_empty_roadmap_means_goal_reached():
    decision = decide(UserState(cv_id=7, has_cv=True, flow_id="r1", flow_kind="reassessment",
                                flow_finished=True, flow_roadmap_version=2,
                                roadmap_version=2, roadmap_items=0, completion_percent=100))

    assert decision.agent == Agent.DONE
    assert decision.endpoint == "/careers/7"
    assert decision.needs_user_input is True


# --- endpoints ---------------------------------------------------------------


def test_agents_endpoint_separates_agents_services_and_storage(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")

    response = client.get("/orchestrator/agents")

    assert response.status_code == 200
    body = response.json()
    agents = {c["name"]: c["module"] for c in body["agent"]}
    services = {c["name"] for c in body["service"]}
    storage = {c["name"] for c in body["storage"]}

    assert agents["gap_agent"] == "module4/gap_agent.py"
    assert "knowledge_agent" in agents
    assert services == {"assessment_session", "progress_tracker"}
    assert "memory" in storage


def test_next_endpoint_returns_the_decision(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")

    with patch("app.main.collect_state", return_value=UserState(cv_id=7, has_cv=True)):
        response = client.get("/orchestrator/7/next")

    assert response.status_code == 200, response.text
    assert response.json()["decision"]["agent"] == "career_discovery_agent"


def test_run_chains_agents_until_user_input(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")

    states = [
        UserState(cv_id=7, has_cv=True),                                  # -> career + job
        UserState(cv_id=7, has_cv=True, flow_id="f1", flow_kind="gap",
                  flow_finished=True),                                    # -> roadmap
        UserState(cv_id=7, has_cv=True, flow_id="f1", flow_kind="gap",
                  flow_finished=True, flow_roadmap_version=1,
                  roadmap_version=1, roadmap_items=1, completion_percent=0),               # -> stop
    ]
    career_trace = [{"agent": "career_discovery_agent", "action": "picked"},
                    {"agent": "gap_agent", "action": "gaps"},
                    {"agent": "assessment_session", "action": "started"}]

    with (
        patch("app.main.collect_state", side_effect=states),
        patch("app.main.run_career_and_gap_agents", return_value=career_trace),
        patch("app.main.roadmap", return_value=make_roadmap()) as build,
    ):
        response = client.post("/orchestrator/7/run", json={})

    assert response.status_code == 200, response.text
    body = response.json()
    assert [s["agent"] for s in body["trace"]] == ["career_discovery_agent", "gap_agent",
                                                "assessment_session", "roadmap_agent"]
    assert body["decision"]["agent"] == "progress_tracker"
    build.assert_called_once()


def test_run_stops_at_cv_upload(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")

    with patch("app.main.collect_state", return_value=UserState(cv_id=7)):
        response = client.post("/orchestrator/7/run", json={})

    assert response.json()["trace"] == []
    assert response.json()["decision"]["agent"] == "profile_agent"


def test_roadmap_rejects_reassessment_flow(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")
    flow = Flow(cv_id=7, analysis=GapAnalysisResult(cv_id=7),
                session=AssessmentSession(cv_id=7, finished=True), kind="reassessment")

    with patch("app.main.get_flow_data", return_value=flow.model_dump(mode="json")):
        response = client.post("/flows/abc/roadmap", json={"hours_per_week": 8})

    assert response.status_code == 409


def test_rebuilding_roadmap_keeps_progress(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")
    flow = Flow(cv_id=7, analysis=GapAnalysisResult(cv_id=7, job_title="Data Analyst"),
                session=AssessmentSession(cv_id=7, finished=True))

    with (
        patch("app.main.get_flow_data", return_value=flow.model_dump(mode="json")),
        patch("app.main.get_memory", return_value=None),
        patch("app.main.get_latest_roadmap", return_value=make_roadmap(status="done")),
        patch("app.main.generate_roadmap", return_value=make_roadmap(version=2)),
        patch("app.main.save_roadmap"),
        patch("app.main.save_flow") as save_flow,
        patch("app.main.add_memory_event"),
    ):
        response = client.post("/flows/abc/roadmap", json={"hours_per_week": 8})

    assert response.status_code == 200, response.text
    assert response.json()["phases"][0]["items"][0]["status"] == "done"
    assert save_flow.call_args.args[2]["roadmap_version"] == 2


def test_reassessment_cannot_be_applied_twice(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")
    flow = Flow(cv_id=7, analysis=GapAnalysisResult(cv_id=7),
                session=AssessmentSession(cv_id=7, finished=True),
                kind="reassessment", roadmap_version=2)

    with patch("app.main.get_flow_data", return_value=flow.model_dump(mode="json")):
        response = client.post("/roadmaps/7/reassess/abc/apply")

    assert response.status_code == 409
    assert "already applied" in response.json()["detail"]


def test_roadmap_needs_a_finished_assessment(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")
    flow = Flow(cv_id=7, analysis=GapAnalysisResult(cv_id=7),
                session=AssessmentSession(cv_id=7, queue=["sql"]))

    with patch("app.main.get_flow_data", return_value=flow.model_dump(mode="json")):
        response = client.post("/flows/abc/roadmap", json={"hours_per_week": 8})

    assert response.status_code == 409
    assert "Finish" in response.json()["detail"]