"""Demo: analyze the gap between a stored CV and a job description.

Usage:
    python -m module4.demo <cv_id>
    python -m module4.demo <cv_id> <job_description.txt>
    python -m module4.demo <cv_id> <job_description.txt> "Lack of SQL experience"
"""

import sys
from pathlib import Path

from module4.root_cause import collect_concepts_to_assess
from module4.schemas import GapAnalysisResult

SAMPLE_JOB = """
Data Analyst

We are looking for a Data Analyst to join our product team.

Requirements:
- 2+ years of experience in data analysis
- Strong SQL and Python skills
- Solid understanding of statistics and hypothesis testing
- Experience designing and analyzing A/B tests
- Experience with AWS

Nice to have:
- Tableau or Power BI
- Docker
"""


def print_result(result: GapAnalysisResult) -> None:
    print(f"\nJob: {result.job_title}")

    print("\nMatched skills:")
    for skill in result.matched_skills or ["(none)"]:
        print(f"  + {skill}")

    print("\nSkill gaps:")
    for gap in result.skill_gaps or []:
        print(f"  - {gap.skill}  [{gap.requirement_type}, {gap.status.value}]")
    if not result.skill_gaps:
        print("  (none)")

    if result.skills_to_verify:
        print("\nSkills to verify (claimed in the CV, no project or job behind them):")
        for skill in result.skills_to_verify:
            print(f"  ! {skill}")

    if result.experience_gap:
        gap = result.experience_gap
        years = "unknown" if gap.user_years is None else gap.user_years
        print(f"\nExperience: job asks {gap.required_years} years, CV shows {years}")

    if result.confirmed_reasons:
        print("\nConfirmed reasons (from the company's feedback):")
        for reason in result.confirmed_reasons:
            print(f"  * {reason}")

    if result.potential_factors:
        print("\nPotential factors (not confirmed):")
        for factor in result.potential_factors:
            print(f"  ? {factor}")

    print("\nSuspected root causes (need an assessment to confirm):")
    for hypothesis in result.root_cause_hypotheses:
        names = [c.concept_name for c in hypothesis.candidates[:3]]
        print(f"  [{hypothesis.gap_kind.value}] {hypothesis.gap_skill}: {', '.join(names)} ...")
    if not result.root_cause_hypotheses:
        print("  (none)")

    targets = collect_concepts_to_assess(result.root_cause_hypotheses)

    if targets:
        print("\nConcepts to test first (they explain the most gaps):")
        for _, name, skills in targets[:5]:
            print(f"  {name}  ->  {', '.join(skills)}")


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

    feedback = sys.argv[3:] or None

    result = analyze_job_gap(
        cv_id=cv_id,
        job_description=job_description,
        feedback=feedback,
    )

    print_result(result)


if __name__ == "__main__":
    main()