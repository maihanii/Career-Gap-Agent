import pytest

from module3.graph_store import build_graph
from module3.schemas import Concept, KnowledgeGraphData, Prerequisite
from module4.schemas import GapStatus
from module5.assessment_session import next_question, start_session, submit_answer
from module5.question_bank import QuestionBankData, get_questions_for_concept
from module5.schemas import Question


def make_graph():
    return build_graph(
        KnowledgeGraphData(
            concepts=[
                Concept(concept_id="ab_testing", name="A/B Testing"),
                Concept(concept_id="statistics", name="Statistics"),
                Concept(concept_id="probability", name="Probability"),
                Concept(concept_id="other", name="Other"),
            ],
            prerequisites=[
                Prerequisite(concept_id="ab_testing", requires_id="statistics"),
                Prerequisite(concept_id="statistics", requires_id="probability"),
            ],
        )
    )


def make_bank():
    questions = []

    for concept_id in ("ab_testing", "statistics", "probability"):
        for number in (1, 2, 3):
            questions.append(
                Question(
                    question_id=f"{concept_id}_{number}",
                    concept_id=concept_id,
                    text="x",
                    options=["a", "b", "c", "d"],
                    correct_index=0,
                    difficulty=number,
                )
            )

    return QuestionBankData(questions=questions)


def run_session(session, graph, bank, knows: dict[str, bool]):
    """Answer every question: right if the user 'knows' the concept, else wrong."""

    while True:
        question = next_question(session, bank)

        if question is None:
            return

        chosen = 0 if knows.get(question.concept_id, False) else 1
        submit_answer(session, question, chosen, graph, bank)


def test_concepts_without_questions_are_dropped():
    session = start_session(["other", "ab_testing"], bank=make_bank())

    assert session.queue == ["ab_testing"]


def test_weakness_leads_to_its_prerequisites_in_order():
    graph, bank = make_graph(), make_bank()
    session = start_session(["ab_testing"], bank=bank)

    run_session(session, graph, bank, knows={})

    asked_concepts = []
    for answer in session.answers:
        if answer.concept_id not in asked_concepts:
            asked_concepts.append(answer.concept_id)

    assert asked_concepts == ["ab_testing", "statistics", "probability"]
    assert all(r.status == GapStatus.VALIDATED for r in session.results.values())
    assert session.finished is True


def test_knowing_a_concept_skips_its_prerequisites():
    graph, bank = make_graph(), make_bank()
    session = start_session(["ab_testing", "statistics", "probability"], bank=bank)

    run_session(session, graph, bank, knows={"ab_testing": True})

    assert list(session.results) == ["ab_testing"]
    assert session.results["ab_testing"].status == GapStatus.REJECTED
    assert session.finished is True


def test_question_for_the_wrong_concept_is_refused():
    graph, bank = make_graph(), make_bank()
    session = start_session(["ab_testing", "statistics"], bank=bank)

    wrong_concept_question = get_questions_for_concept("statistics", bank)[0]

    with pytest.raises(ValueError):
        submit_answer(session, wrong_concept_question, 0, graph, bank)


def test_question_limit_ends_the_session(monkeypatch):
    monkeypatch.setattr("module5.assessment_session.MAX_TOTAL_QUESTIONS", 2)

    graph, bank = make_graph(), make_bank()
    session = start_session(["ab_testing"], bank=bank)

    run_session(session, graph, bank, knows={})

    assert len(session.answers) == 2
    assert session.finished is True