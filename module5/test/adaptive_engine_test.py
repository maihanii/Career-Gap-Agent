from module4.schemas import GapStatus
from module5.adaptive_engine import check_answer, concept_decision, record_answer
from module5.schemas import ConceptResult, Question


def make_question():
    return Question(
        question_id="q1",
        concept_id="sql",
        text="x",
        options=["a", "b", "c", "d"],
        correct_index=1,
    )


def run_answers(outcomes: list[bool]) -> ConceptResult:
    result = ConceptResult(concept_id="sql", concept_name="SQL")
    question = make_question()

    for ok in outcomes:
        record_answer(result, check_answer(question, 1 if ok else 0))

    return result


def test_correct_wrong_and_dont_know():
    q = make_question()

    assert check_answer(q, 1).is_correct is True
    assert check_answer(q, 0).is_correct is False
    assert check_answer(q, None).is_correct is False


def test_no_answers_yet_keeps_asking():
    assert concept_decision(run_answers([]), 3) is None


def test_two_correct_stops_early():
    assert concept_decision(run_answers([True, True]), 3) == GapStatus.REJECTED


def test_two_wrong_stops_early():
    assert concept_decision(run_answers([False, False]), 3) == GapStatus.VALIDATED


def test_split_answers_need_a_third_question():
    assert concept_decision(run_answers([True, False]), 3) is None


def test_third_question_decides():
    assert concept_decision(run_answers([True, False, True]), 3) == GapStatus.REJECTED
    assert concept_decision(run_answers([True, False, False]), 3) == GapStatus.VALIDATED


def test_bank_runs_out_of_questions():
    assert concept_decision(run_answers([True, False]), 2) == GapStatus.REJECTED
    assert concept_decision(run_answers([False]), 1) == GapStatus.VALIDATED