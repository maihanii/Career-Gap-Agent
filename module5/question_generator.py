"""Generate DRAFT assessment questions with an LLM.

Run offline, then review the draft by hand before using it:
    python -m module5.question_generator              # all concepts
    python -m module5.question_generator sql python   # only these concepts
"""

import json
import random
import sys

from pydantic import BaseModel, Field

from module3.graph_store import get_concept, get_graph
from module5.question_bank import DATA_DIR
from module5.schemas import Question

DRAFT_PATH = DATA_DIR / "question_bank_draft.json"
QUESTIONS_PER_CONCEPT = 3


class GeneratedQuestion(BaseModel):
    text: str
    correct_answer: str
    wrong_answers: list[str] = Field(min_length=3, max_length=3)
    difficulty: int = Field(ge=1, le=3)
    explanation: str


class GeneratedQuestions(BaseModel):
    questions: list[GeneratedQuestion]


def generate_for_concept(concept) -> list[Question]:
    from langchain_core.messages import HumanMessage, SystemMessage

    from module1.llm_setup import get_llm

    system_prompt = f"""
You write multiple-choice questions for a skills assessment.

Write exactly {QUESTIONS_PER_CONCEPT} questions that test ONE concept.

RULES:
1. Test understanding, not memorization of trivia or exact syntax.
2. Each question has exactly one clearly correct answer and 3 wrong answers.
3. Wrong answers must be plausible: base them on common misconceptions.
4. Keep all answers similar in length. Never use "all of the above".
5. Each question must be understandable on its own.
6. difficulty: 1 = basic idea, 2 = applying it, 3 = tricky case or misconception.
   Use difficulty 1, 2 and 3 once each.
7. explanation: one or two sentences on why the correct answer is right.
"""

    response = get_llm().with_structured_output(GeneratedQuestions).invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=(
                f"Concept: {concept.name}\n"
                f"Description: {concept.description}\n"
                f"Category: {concept.category}"
            )
        ),
    ])

    questions = []

    for number, item in enumerate(response.questions, start=1):
        question_id = f"{concept.concept_id}_{number:02d}"

        options = [item.correct_answer, *item.wrong_answers]
        random.Random(question_id).shuffle(options)

        questions.append(
            Question(
                question_id=question_id,
                concept_id=concept.concept_id,
                text=item.text,
                options=options,
                correct_index=options.index(item.correct_answer),
                difficulty=item.difficulty,
                explanation=item.explanation,
            )
        )

    return questions


def load_draft() -> list[dict]:
    if not DRAFT_PATH.is_file():
        return []

    with DRAFT_PATH.open("r", encoding="utf-8") as file:
        return json.load(file).get("questions", [])


def save_draft(questions: list[dict]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = DRAFT_PATH.with_suffix(".tmp")
    with temp_path.open("w", encoding="utf-8") as file:
        json.dump({"questions": questions}, file, indent=2, ensure_ascii=False)
    temp_path.replace(DRAFT_PATH)


def main():
    graph = get_graph()
    wanted = sys.argv[1:] or list(graph.nodes)

    questions = load_draft()
    done = {q["concept_id"] for q in questions}

    for concept_id in wanted:
        concept = get_concept(graph, concept_id)

        if concept is None:
            print(f"Skipping unknown concept: {concept_id}")
            continue

        if concept_id in done:
            print(f"Already generated: {concept_id}")
            continue

        print(f"Generating: {concept.name} ...")

        try:
            new_questions = generate_for_concept(concept)
        except Exception as error:
            print(f"  failed: {error}")
            continue

        questions.extend(q.model_dump() for q in new_questions)
        save_draft(questions)

    print(f"\nDraft has {len(questions)} questions: {DRAFT_PATH}")


if __name__ == "__main__":
    main()