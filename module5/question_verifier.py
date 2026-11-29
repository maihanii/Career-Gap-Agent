"""Check draft questions with a second LLM pass and flag suspicious ones.

The LLM solves each question WITHOUT seeing the answer key. If it disagrees
with the key, or says the question is unclear, the question is flagged for
manual review. This only ranks what to review first; it is not a guarantee.

    python -m module5.question_verifier
"""

import json
import os
from typing import Literal

from pydantic import BaseModel

from module5.question_bank import DATA_DIR
from module5.question_generator import load_draft
from module5.schemas import Question

REPORT_PATH = DATA_DIR / "question_review_report.json"
LETTERS = "ABCD"


class SolveResult(BaseModel):
    answer: Literal["A", "B", "C", "D"]
    ambiguous: bool
    reason: str


def get_verifier_llm():
    from module1.llm_setup import llm  # also loads .env

    model = os.getenv("OPENROUTER_VERIFIER_MODEL")

    if not model:
        return llm

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model,
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        temperature=0,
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
        f"{LETTERS[i]}. {option}" for i, option in enumerate(question.options)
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
    llm = get_verifier_llm()

    questions = [Question.model_validate(q) for q in load_draft()]
    report = load_report()
    done = {item["question_id"] for item in report}

    for question in questions:
        if question.question_id in done:
            continue

        print(f"Checking {question.question_id} ...")

        try:
            report.append(verify_question(question, llm))
        except Exception as error:
            print(f"  failed: {error}")
            continue

        save_report(report)

    flagged = [item for item in report if item["status"] == "review"]

    print(f"\nChecked {len(report)} questions, {len(flagged)} need review:\n")

    for item in flagged:
        print(
            f"{item['question_id']}: key says {item['key']}, "
            f"LLM chose {item['llm_answer']}"
            f"{' (ambiguous)' if item['ambiguous'] else ''}"
        )
        print(f"    {item['reason']}")


if __name__ == "__main__":
    main()