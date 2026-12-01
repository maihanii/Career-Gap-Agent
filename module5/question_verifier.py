
"""Check assessment questions with a second LLM pass and flag suspicious ones.

The LLM solves each question WITHOUT seeing the answer key.
Disagreements and ambiguous questions are flagged for manual review.

    python -m module5.question_verifier
"""

import json
import os
from typing import Literal

from pydantic import BaseModel

from module5.question_bank import BANK_PATH, DATA_DIR, load_bank
from module5.schemas import Question

REPORT_PATH = DATA_DIR / "question_review_report.json"
LETTERS = "ABCD"


class SolveResult(BaseModel):
    answer: Literal["A", "B", "C", "D"]
    ambiguous: bool
    reason: str


def get_verifier_llm():
    from module1.llm_setup import get_llm

    model = os.getenv("OPENROUTER_VERIFIER_MODEL")
    return get_llm(model=model) if model else get_llm()


def verify_question(question: Question, llm) -> dict:
    from langchain_core.messages import HumanMessage, SystemMessage

    system_prompt = """
You are an expert answering a multiple-choice question.

Pick the single best answer. Set ambiguous to true if more than one option
could reasonably be correct, or if the question is unclear or incomplete.
Give a one-sentence reason.
"""

    options_text = "\n".join(
        f"{LETTERS[i]}. {option}"
        for i, option in enumerate(question.options)
    )

    result = llm.with_structured_output(SolveResult).invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"{question.text}\n\n{options_text}"),
    ])

    key_letter = LETTERS[question.correct_index]
    agrees = result.answer == key_letter

    return {
        "question_id": question.question_id,
        "concept_id": question.concept_id,
        "key": key_letter,
        "llm_answer": result.answer,
        "ambiguous": result.ambiguous,
        "reason": result.reason,
        "status": "ok" if agrees and not result.ambiguous else "review",
        "question_snapshot": question.model_dump(),
    }


def load_report() -> list[dict]:
    if not REPORT_PATH.is_file():
        return []

    with REPORT_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_report(report: list[dict]) -> None:
    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)


def main():
    # Load and validate the actual question bank.
    bank = load_bank()
    questions = bank.questions

    if not questions:
        print("The question bank is empty.")
        return

    print(f"Loaded {len(questions)} questions from: {BANK_PATH}")

    report = load_report()
    done = {item["question_id"]: item for item in report}

    llm = get_verifier_llm()
    checked_now = 0

    for question in questions:
        old_result = done.get(question.question_id)
        current_snapshot = question.model_dump()

        # Skip only if the saved result belongs to this exact question version.
        if old_result and old_result.get("question_snapshot") == current_snapshot:
            continue

        print(f"Checking {question.question_id} ...")

        try:
            new_result = verify_question(question, llm)
        except Exception as error:
            print(f"  failed: {error}")
            continue

        if old_result:
            report[report.index(old_result)] = new_result
        else:
            report.append(new_result)

        done[question.question_id] = new_result
        checked_now += 1
        save_report(report)

    flagged = [item for item in report if item["status"] == "review"]

    print(
        f"\nChecked {checked_now} questions in this run, "
        f"{len(flagged)} need review in total:\n"
    )

    for item in flagged:
        print(
            f"{item['question_id']}: key says {item['key']}, "
            f"LLM chose {item['llm_answer']}"
            f"{' (ambiguous)' if item['ambiguous'] else ''}"
        )
        print(f"    {item['reason']}")


if __name__ == "__main__":
    main()
