"""Demo: from a stored CV to an assessment report.

Usage:
    python -m module5.demo <cv_id>
    python -m module5.demo <cv_id> <job_description.txt>
"""

import string
import sys
from pathlib import Path

from module4.demo import SAMPLE_JOB
from module4.root_cause import collect_assessment_targets
from module5.assessment_session import next_question, start_session, submit_answer
from module5.schemas import AssessmentReport, Question
from module5.validator import apply_results, build_report


class QuitAssessment(Exception):
    pass


def ask(question: Question, number: int) -> int | None:
    """Show one question in the terminal. Returns the chosen index, or None."""

    print(f"\nQuestion {number}: {question.text}")

    for index, option in enumerate(question.options):
        print(f"  {string.ascii_uppercase[index]}. {option}")

    letters = string.ascii_uppercase[: len(question.options)]

    while True:
        reply = input("Your answer (letter, ? = I don't know, q = quit): ").strip().upper()

        if reply == "?":
            return None

        if reply == "Q":
            raise QuitAssessment

        if len(reply) == 1 and reply in letters:
            return letters.index(reply)

        print("  Please type one of the letters, ? or q.")


def print_report(report: AssessmentReport) -> None:
    print(f"\n=== Assessment report ({report.questions_asked} questions) ===")

    print("\nConfirmed knowledge gaps:")
    for gap in report.knowledge_gaps:
        print(f"  ! {gap.concept_name}  ({gap.correct}/{gap.asked} correct)")
        print(f"      explains: {', '.join(gap.explains)}")
    if not report.knowledge_gaps:
        print("  (none)")

    print("\nConcepts you know (suspicion rejected):")
    for name in report.cleared_concepts or ["(none)"]:
        print(f"  + {name}")

    print("\nNot tested (no evidence either way):")
    for name in report.untested_concepts or ["(none)"]:
        print(f"  ? {name}")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    from module4.gap_agent import analyze_job_gap

    cv_id = int(sys.argv[1])

    if len(sys.argv) > 2:
        job_description = Path(sys.argv[2]).read_text(encoding="utf-8")
    else:
        job_description = SAMPLE_JOB

    result = analyze_job_gap(cv_id=cv_id, job_description=job_description)

    # Same target selection as the API: missing skills, skills to verify, then prerequisites.
    targets = collect_assessment_targets(result)

    if not targets:
        print("The gap analysis found nothing to assess.")
        return

    session = start_session(targets, cv_id=cv_id)

    if session.finished:
        print("None of the suspected concepts have questions in the bank yet.")
        return

    print(f"\n{len(targets)} concepts are suspected. Starting the assessment...")

    number = 0

    try:
        while True:
            question = next_question(session)

            if question is None:
                break

            number += 1
            chosen = ask(question, number)
            answer = submit_answer(session, question, chosen)

            print("  Correct." if answer.is_correct else "  Not quite.")

    except QuitAssessment:
        print("\nAssessment stopped early.")

    updated = apply_results(result.root_cause_hypotheses, session)
    print_report(build_report(updated, session))


if __name__ == "__main__":
    main()