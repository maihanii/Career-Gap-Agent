"""Rules for grading answers and deciding when a concept has been tested enough."""

from module4.schemas import GapStatus
from module5.schemas import Answer, ConceptResult, Question

MAX_QUESTIONS_PER_CONCEPT = 3
ANSWERS_NEEDED_TO_DECIDE = 2


def check_answer(question: Question, chosen_index: int | None) -> Answer:
    """Grade one answer. chosen_index=None means "I don't know"."""

    is_correct = chosen_index is not None and chosen_index == question.correct_index

    return Answer(
        question_id=question.question_id,
        concept_id=question.concept_id,
        chosen_index=chosen_index,
        is_correct=is_correct,
    )


def record_answer(result: ConceptResult, answer: Answer) -> None:
    """Add one graded answer to the concept's running score."""

    result.asked += 1

    if answer.is_correct:
        result.correct += 1


def concept_decision(result: ConceptResult, questions_available: int) -> GapStatus | None:
    """Decide if the concept has been tested enough.

    Returns VALIDATED (the weakness is confirmed), REJECTED (the user knows
    the concept), or None (ask another question).
    """

    if result.asked == 0:
        return None

    wrong = result.asked - result.correct

    if result.correct >= ANSWERS_NEEDED_TO_DECIDE:
        return GapStatus.REJECTED

    if wrong >= ANSWERS_NEEDED_TO_DECIDE:
        return GapStatus.VALIDATED

    if result.asked >= min(MAX_QUESTIONS_PER_CONCEPT, questions_available):
        # No more questions to ask: a tie counts as "knows it".
        return GapStatus.REJECTED if result.correct * 2 >= result.asked else GapStatus.VALIDATED

    return None