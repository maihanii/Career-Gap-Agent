from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app, Flow
from module4.schemas import (
    GapAnalysisResult,
    RootCauseHypothesis,
    GapStatus,
)
from module5.schemas import (
    AssessmentSession,
    Question,
    Answer,
    ConceptResult,
)
from RAG_module7.schemas import UserMemory


client = TestClient(
    app,
    headers={"X-API-Key": "test-api-key"},
)


def test_completed_assessment_is_saved_to_memory(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")

    flow_id = "test-assessment-memory"

    question = Question(
        question_id="q1",
        concept_id="statistics",
        text="What is the mean?",
        options=["Average", "Median"],
        correct_index=0,
    )

    session = AssessmentSession(
        cv_id=99991,
        queue=["statistics"],
        answers=[
            Answer(
                question_id="q1",
                concept_id="statistics",
                chosen_index=0,
                is_correct=True,
            )
        ],
        results={
            "statistics": ConceptResult(
                concept_id="statistics",
                concept_name="Statistics",
                asked=1,
                correct=1,
                status=GapStatus.REJECTED,
            )
        },
        finished=True,
    )

    analysis = GapAnalysisResult(
        cv_id=99991,
        job_title="Data Scientist",
        root_cause_hypotheses=[
            RootCauseHypothesis(
                gap_skill="Statistics",
                concept_id="statistics",
            )
        ],
    )

    flow = Flow(
        cv_id=99991,
        analysis=analysis,
        session=session,
    )

    flow_data = flow.model_dump(mode="json")

    memory = UserMemory(
        cv_id=99991,
        target_career="Data Scientist",
    )

    with (
        patch("app.main.get_flow_data", return_value=flow_data),
        patch("app.main.save_flow") as save_flow,
        patch(
            "app.main.next_question",
            side_effect=[question, None],
        ),
        patch("app.main.submit_answer") as submit,
        patch("app.main.get_memory", return_value=memory),
        patch("app.main.save_memory") as save,
        patch("app.main.add_memory_event") as add_event,
    ):
        submit.return_value = Answer(
            question_id="q1",
            concept_id="statistics",
            chosen_index=0,
            is_correct=True,
        )

        response = client.post(
            f"/flows/{flow_id}/answer",
            json={"question_id": "q1", "chosen_index": 0},
        )

    assert response.status_code == 200, response.text
    assert "report" in response.json()

    save_flow.assert_called_once()

    save.assert_called_once()
    saved_memory = save.call_args.args[0]

    assert saved_memory.cv_id == 99991
    assert saved_memory.target_career == "Data Scientist"
    assert saved_memory.assessment_summary["questions_asked"] == 1

    add_event.assert_called_once()
    event = add_event.call_args.args[0]
    assert event.event_type == "assessment_completed"


def test_reassessment_is_saved_to_memory(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")

    flow_id = "test-reassessment-memory"

    question = Question(
        question_id="q2",
        concept_id="statistics",
        text="What is the mean?",
        options=["Average", "Median"],
        correct_index=0,
    )

    session = AssessmentSession(
        cv_id=99994,
        queue=["statistics"],
        finished=True,
    )

    analysis = GapAnalysisResult(
        cv_id=99994,
        job_title="Data Scientist",
    )

    flow = Flow(
        cv_id=99994,
        analysis=analysis,
        session=session,
    )

    flow_data = flow.model_dump(mode="json")

    memory = UserMemory(
        cv_id=99994,
        target_career="Data Scientist",
        assessment_summary={"previous_assessment": True},
    )

    with (
        patch("app.main.get_flow_data", return_value=flow_data),
        patch("app.main.save_flow") as save_flow,
        patch(
            "app.main.next_question",
            side_effect=[question, None],
        ),
        patch("app.main.submit_answer") as submit,
        patch("app.main.get_memory", return_value=memory),
        patch("app.main.save_memory") as save,
        patch("app.main.add_memory_event") as add_event,
    ):
        submit.return_value = Answer(
            question_id="q2",
            concept_id="statistics",
            chosen_index=0,
            is_correct=True,
        )

        response = client.post(
            f"/flows/{flow_id}/answer",
            json={"question_id": "q2", "chosen_index": 0},
        )

    assert response.status_code == 200, response.text
    save_flow.assert_called_once()

    saved_memory = save.call_args.args[0]
    assert saved_memory.assessment_summary["questions_asked"] == 0

    event = add_event.call_args.args[0]
    assert event.event_type == "reassessment_completed"

def test_reassessment_shows_confidence_before_and_after(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")

    question = Question(
        question_id="q3",
        concept_id="statistics",
        text="What is the mean?",
        options=["Average", "Median"],
        correct_index=0,
    )
    session = AssessmentSession(
        cv_id=99995,
        queue=["statistics"],
        results={
            "statistics": ConceptResult(
                concept_id="statistics",
                concept_name="Statistics",
                asked=3,
                correct=3,
                status=GapStatus.REJECTED,
            )
        },
        finished=True,
    )
    flow = Flow(cv_id=99995, analysis=GapAnalysisResult(cv_id=99995), session=session)
    memory = UserMemory(
        cv_id=99995,
        assessment_summary={"knowledge_confidence": {"Statistics": 25.0}},
    )

    with (
        patch("app.main.get_flow_data", return_value=flow.model_dump(mode="json")),
        patch("app.main.save_flow"),
        patch("app.main.next_question", side_effect=[question, None]),
        patch("app.main.submit_answer") as submit,
        patch("app.main.get_memory", return_value=memory),
        patch("app.main.save_memory") as save,
        patch("app.main.add_memory_event"),
    ):
        submit.return_value = Answer(
            question_id="q3", concept_id="statistics", chosen_index=0, is_correct=True
        )
        response = client.post(
            "/flows/x/answer", json={"question_id": "q3", "chosen_index": 0}
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["confidence"] == {"Statistics": 80.0}
    assert body["confidence_changes"] == {"Statistics": {"before": 25.0, "after": 80.0}}
    summary = save.call_args.args[0].assessment_summary
    assert summary["knowledge_confidence"]["Statistics"] == 80.0