"""Demo: stored CV -> gap analysis -> assessment -> personalized roadmap.

Usage:
    python -m module6.demo <cv_id>
    python -m module6.demo <cv_id> <job_description.txt>
    python -m module6.demo <cv_id> <job_description.txt> <hours_per_week>
"""

import sys
from pathlib import Path

from module4.demo import SAMPLE_JOB
from module4.root_cause import collect_assessment_targets
from module5.assessment_session import next_question, start_session, submit_answer
from module5.demo import QuitAssessment, ask, print_report
from module5.validator import apply_results, build_report
from module6.gap_adapter import roadmap_inputs
from module6.roadmap_agent import generate_roadmap
from module6.schemas import Roadmap, UserConstraints


def run_assessment(session) -> None:
    """Ask questions in the terminal until the session ends or the user quits."""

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


def print_roadmap(roadmap: Roadmap) -> None:
    print(
        f"\n=== Roadmap v{roadmap.version} | {roadmap.target_career} | "
        f"{roadmap.total_hours}h | {roadmap.total_weeks} weeks ==="
    )

    names = {item.key: item.skill for item in roadmap.all_items()}

    for phase in roadmap.phases:
        print(f"\n{phase.title}  (weeks {phase.start_week}-{phase.end_week}, {phase.est_hours}h)")

        for item in phase.items:
            tag = "prerequisite" if item.is_prerequisite else item.importance
            print(
                f"  - {item.skill}: {item.current_level} -> {item.target_level} "
                f"[{tag}] {item.est_hours}h"
            )
            print(f"      why: {item.reason}")

            if item.depends_on:
                after = ", ".join(names.get(key, key) for key in item.depends_on)
                print(f"      after: {after}")

            for resource in item.resources:
                print(f"      * {resource.title} ({resource.level}, {resource.est_hours}h) {resource.url}")

        print(f"  checkpoint: {phase.checkpoint}")

    if not roadmap.phases:
        print("  (nothing to learn - no validated gaps)")

    if roadmap.completed_skills:
        print("\nCompleted:", ", ".join(roadmap.completed_skills))

    for warning in roadmap.warnings:
        print("WARNING:", warning)


def build_roadmap(cv_id: int, job_description: str, hours_per_week: float = 8.0) -> Roadmap:
    """Gap analysis + assessment in the terminal, then the roadmap."""

    from module4.gap_agent import analyze_job_gap

    result = analyze_job_gap(cv_id=cv_id, job_description=job_description)

    # Same target selection as the API: missing skills, skills to verify, then prerequisites.
    targets = collect_assessment_targets(result)
    session = start_session(targets, cv_id=cv_id)
    report = None

    if session.finished:
        print("\nNo suspected concepts to test. Building the roadmap from the job gaps only.")
    else:
        print(f"\n{len(targets)} concepts are suspected. Starting the assessment...")
        run_assessment(session)

        updated = apply_results(result.root_cause_hypotheses, session)
        report = build_report(updated, session)
        print_report(report)

    gaps, known = roadmap_inputs(result, report, session)

    return generate_roadmap(
        gaps=gaps,
        known_skills=known,
        cv_id=cv_id,
        target_career=result.job_title or "Target job",
        constraints=UserConstraints(hours_per_week=hours_per_week),
    )


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    cv_id = int(sys.argv[1])

    if len(sys.argv) > 2:
        job_description = Path(sys.argv[2]).read_text(encoding="utf-8")
    else:
        job_description = SAMPLE_JOB

    hours_per_week = float(sys.argv[3]) if len(sys.argv) > 3 else 8.0

    print_roadmap(build_roadmap(cv_id, job_description, hours_per_week))


if __name__ == "__main__":
    main()