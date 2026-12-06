"""Check assessment questions with a second LLM pass and flag suspicious ones.

The LLM solves each question WITHOUT seeing the answer key.
Disagreements and ambiguous questions are flagged for manual review.

Run:
    python -m module5.question_verifier

It saves as it goes, stops on 402 (no credits), and Ctrl+C is safe:
run it again and it continues with the questions not checked yet.
"""

import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from module5.question_bank import load_bank
from module5.schemas import Question

LETTERS = "ABCD"
MAX_TOKENS = 300
SAVE_EVERY = 20


class SolveResult(BaseModel):
    answer: Literal["A", "B", "C", "D"]
    ambiguous: bool
    reason: str


def get_report_path() -> Path:
    configured_path = os.getenv("QUESTION_REVIEW_REPORT_PATH")

    return (
        Path(configured_path)
        if configured_path
        else Path(__file__).parent / "data" / "question_review_report.json"
    )


def get_verifier_llm():
    import module1.llm_setup  # noqa: F401  (loads module1/.env)
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=os.getenv("OPENROUTER_VERIFIER_MODEL") or os.getenv("OPENROUTER_MODEL"),
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        temperature=0,
        timeout=60,
        max_retries=2,
        max_tokens=MAX_TOKENS,
    )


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


def load_report(path: Path) -> list[dict]:
    if not path.is_file():
        return []

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_report(report: list[dict], path: Path) -> None:
    """Write to a temp file first, so a stop never leaves a half-written report."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(".tmp")

    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    temp_path.replace(path)


def main():
    bank = load_bank()
    questions = bank.questions
    report_path = get_report_path()

    if not questions:
        print("The question bank is empty.")
        return

    report = load_report(report_path)
    position = {item["question_id"]: i for i, item in enumerate(report)}

    todo = [
        question for question in questions
        if question.question_id not in position
        or report[position[question.question_id]].get("question_snapshot") != question.model_dump()
    ]

    print(f"Loaded {len(questions)} questions, {len(todo)} to check.")

    llm = get_verifier_llm()
    checked_now = 0

    try:
        for question in todo:
            try:
                new_result = verify_question(question, llm)
            except Exception as error:
                print(f"  failed {question.question_id}: {error}")

                if "402" in str(error):
                    print("No credits left (402). Stopping; run again later to continue.")
                    break

                continue

            if question.question_id in position:
                report[position[question.question_id]] = new_result
            else:
                position[question.question_id] = len(report)
                report.append(new_result)

            checked_now += 1

            if checked_now % SAVE_EVERY == 0:
                save_report(report, report_path)
                print(f"{checked_now} / {len(todo)} checked")
    except KeyboardInterrupt:
        print("\nStopped. Saving what was checked ...")
    finally:
        save_report(report, report_path)

    flagged = [item for item in report if item["status"] == "review"]

    print(
        f"\nChecked {checked_now} questions in this run. "
        f"{len(flagged)} of {len(report)} need review. Report: {report_path}"
    )


if __name__ == "__main__":
    main()