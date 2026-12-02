
"""Load and query the assessment question bank."""

import json
import os
from functools import lru_cache
from pathlib import Path

import networkx as nx
from pydantic import BaseModel, Field

from module3.graph_store import get_graph
from module5.schemas import Question


class QuestionBankData(BaseModel):
    questions: list[Question] = Field(default_factory=list)


def validate_bank(data: QuestionBankData, graph: nx.DiGraph) -> None:
    seen_ids = set()

    for question in data.questions:
        if question.question_id in seen_ids:
            raise ValueError(f"Duplicate question_id: {question.question_id}")
        seen_ids.add(question.question_id)

        if question.concept_id not in graph:
            raise ValueError(
                f"Question {question.question_id} uses unknown concept: "
                f"{question.concept_id}"
            )


def load_bank(
    path: str | Path | None = None,
    graph: nx.DiGraph | None = None,
) -> QuestionBankData:
    if path is None:
        configured_path = os.getenv("QUESTION_BANK_PATH")

        if not configured_path:
            raise RuntimeError(
                "QUESTION_BANK_PATH is not configured. "
                "Set it to the private question_bank.json location."
            )

        file_path = Path(configured_path)
    else:
        file_path = Path(path)

    if not file_path.is_file():
        raise FileNotFoundError(f"Question bank not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as file:
        raw = json.load(file)

    data = QuestionBankData.model_validate(raw)
    validate_bank(data, graph if graph is not None else get_graph())

    return data


@lru_cache(maxsize=1)
def get_bank() -> QuestionBankData:
    """Return the cached default question bank."""

    return load_bank()


def get_questions_for_concept(
    concept_id: str,
    bank: QuestionBankData | None = None,
) -> list[Question]:
    """All questions for one concept, easiest first."""

    bank = bank or get_bank()
    matching = [q for q in bank.questions if q.concept_id == concept_id]

    return sorted(matching, key=lambda q: (q.difficulty, q.question_id))


def concepts_with_questions(bank: QuestionBankData | None = None) -> set[str]:
    bank = bank or get_bank()

    return {q.concept_id for q in bank.questions}
