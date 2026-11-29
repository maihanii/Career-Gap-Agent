"""Run an adaptive assessment over the knowledge graph.

In short:
- test the queued concepts one at a time (best first),
- if the user KNOWS a concept, its prerequisites are probably known too,
  so they are skipped (they stay untested, never marked as known),
- if the user is WEAK in a concept, its direct prerequisites are tested
  next, to find where the weakness starts.
"""

import networkx as nx

from module3.graph_store import get_concept, get_graph
from module4.schemas import GapStatus
from module5.adaptive_engine import check_answer, concept_decision, record_answer
from module5.question_bank import (
    QuestionBankData,
    get_bank,
    get_questions_for_concept,
)
from module5.schemas import Answer, AssessmentSession, ConceptResult, Question

MAX_TOTAL_QUESTIONS = 20


def start_session(
    targets: list[str],
    cv_id: int | None = None,
    bank: QuestionBankData | None = None,
) -> AssessmentSession:
    """Create a session. `targets` are concept ids, best first.

    Concepts that have no questions in the bank are dropped.
    """

    bank = bank if bank is not None else get_bank()
    available = {q.concept_id for q in bank.questions}

    queue = []

    for concept_id in targets:
        if concept_id in available and concept_id not in queue:
            queue.append(concept_id)

    return AssessmentSession(cv_id=cv_id, queue=queue, finished=not queue)


def _next_unasked(
    session: AssessmentSession,
    concept_id: str,
    bank: QuestionBankData,
) -> Question | None:
    asked = {answer.question_id for answer in session.answers}

    for question in get_questions_for_concept(concept_id, bank):
        if question.question_id not in asked:
            return question

    return None


def next_question(
    session: AssessmentSession,
    bank: QuestionBankData | None = None,
) -> Question | None:
    """The next question to show, or None when the assessment is over."""

    bank = bank if bank is not None else get_bank()

    while session.queue and not session.finished:
        question = _next_unasked(session, session.queue[0], bank)

        if question is not None:
            return question

        session.queue.pop(0)  # nothing left to ask for this concept

    session.finished = True

    return None


def _update_queue(
    session: AssessmentSession,
    concept_id: str,
    decision: GapStatus,
    graph: nx.DiGraph,
    bank: QuestionBankData,
) -> None:
    if decision == GapStatus.REJECTED:
        # The user knows this concept: skip everything it builds on.
        skipped = nx.descendants(graph, concept_id)
        session.queue = [c for c in session.queue if c not in skipped]

    elif decision == GapStatus.VALIDATED:
        # Confirmed weakness: look at its direct prerequisites first.
        available = {q.concept_id for q in bank.questions}

        first = [
            p
            for p in sorted(graph.successors(concept_id))
            if p in available and p not in session.results
        ]

        session.queue = first + [c for c in session.queue if c not in first]


def submit_answer(
    session: AssessmentSession,
    question: Question,
    chosen_index: int | None,
    graph: nx.DiGraph | None = None,
    bank: QuestionBankData | None = None,
) -> Answer:
    """Grade an answer, update the score, and move the queue forward."""

    graph = graph if graph is not None else get_graph()
    bank = bank if bank is not None else get_bank()

    if not session.queue or question.concept_id != session.queue[0]:
        raise ValueError("This question is not for the concept being tested.")

    if question.question_id in {a.question_id for a in session.answers}:
        raise ValueError("This question was already answered.")

    answer = check_answer(question, chosen_index)
    session.answers.append(answer)

    result = session.results.get(question.concept_id)

    if result is None:
        concept = get_concept(graph, question.concept_id)

        result = ConceptResult(
            concept_id=question.concept_id,
            concept_name=concept.name if concept else question.concept_id,
        )
        session.results[question.concept_id] = result

    record_answer(result, answer)

    available = len(get_questions_for_concept(question.concept_id, bank))
    decision = concept_decision(result, available)

    if decision is not None:
        result.status = decision
        session.queue.pop(0)
        _update_queue(session, question.concept_id, decision, graph, bank)

    if len(session.answers) >= MAX_TOTAL_QUESTIONS or not session.queue:
        session.finished = True

    return answer