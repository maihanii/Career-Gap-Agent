"""Generate DRAFT assessment questions with an LLM.

Run offline, then review the draft by hand before using it:
    python -m module5.question_generator              # all concepts
    python -m module5.question_generator sql python   # only these concepts
    python -m module5.question_generator --file module5/data/knowledge_concepts.txt
"""

import json
import random
import sys
from pathlib import Path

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


def generate_for_concept(concept, used_by: list[str] | None = None) -> list[Question]:
    from langchain_core.messages import HumanMessage, SystemMessage

    from module1.llm_setup import get_llm

    system_prompt = f"""
You write multiple-choice questions for a skills assessment.

Write exactly {QUESTIONS_PER_CONCEPT} questions that test ONE concept.

RULES:
1. Test understanding, not memorization of trivia or exact syntax.
2. Each question has exactly one clearly correct answer and 3 wrong answers.
3. Wrong answers must be plausible to someone who has not studied this concept:
   use real misconceptions, or statements that are true for a related concept.
   Never write a wrong answer that is obviously negative, absurd or off-topic.
4. The correct answer must NOT be the longest option. At least one wrong answer
   must be as long as or longer than the correct answer, with the same level of
   detail. Never use "all of the above".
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
                + (f"\nNeeded by these occupations: {', '.join(used_by)}" if used_by else "")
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


def occupations_by_concept(limit: int = 5) -> dict[str, list[str]]:
    """Up to `limit` occupations that need each ESCO concept (context for the LLM)."""

    base = Path(__file__).resolve().parents[1] / "module2" / "data"
    dataset = json.loads((base / "esco_career_dataset.json").read_text(encoding="utf-8"))
    esco_map = json.loads((base / "esco_concept_map.json").read_text(encoding="utf-8"))["map"]
    result: dict[str, list[str]] = {}

    for career in dataset:
        names = career.get("required_knowledge", []) + career.get("optional_knowledge", [])

        for name in names:
            concept_id = esco_map.get(name.strip().casefold())
            titles = result.setdefault(concept_id, []) if concept_id else None

            if titles is not None and len(titles) < limit and career["title"] not in titles:
                titles.append(career["title"])

    return result


def main():
    graph = get_graph()
    args = sys.argv[1:]

    if len(args) == 2 and args[0] == "--file":
        wanted = Path(args[1]).read_text(encoding="utf-8").split()
    else:
        wanted = args or list(graph.nodes)

    used_by = occupations_by_concept()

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
            new_questions = generate_for_concept(concept, used_by.get(concept_id))
        except Exception as error:
            print(f"  failed: {error}")

            if "402" in str(error):
                print("No credits left (402). Stopping; run again later to continue.")
                break

            continue

        questions.extend(q.model_dump() for q in new_questions)
        save_draft(questions)

    print(f"\nDraft has {len(questions)} questions: {DRAFT_PATH}")


if __name__ == "__main__":
    main()