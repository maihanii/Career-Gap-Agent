"""Gap Agent: job analysis and hidden knowledge gap detection in one agent.

Flow:
1. Extract the job's requirements.
2. Compare them with the user's CV and find the gaps.
3. Record rejection feedback honestly (confirmed vs potential).
4. Ask the knowledge graph for suspected root causes.

Root causes stay "suspected" until assessment evidence exists.
"""

from module1.skill_normalizer import normalize_skills
from module4.gap_analyzer import analyze_gaps
from module4.root_cause import build_root_cause_hypotheses
from module4.schemas import GapAnalysisResult, JobRequirements


def build_user_skills(extracted_data: dict) -> list[str]:
    """Collect the user's skills from a stored CV profile."""

    if not isinstance(extracted_data, dict):
        raise ValueError("Invalid extracted CV data.")

    skills = []

    for field in ("all_skills", "skills"):
        values = extracted_data.get(field) or []

        if isinstance(values, list):
            skills.extend(item for item in values if isinstance(item, str))

    return normalize_skills(skills)


def run_gap_analysis(
    job: JobRequirements,
    extracted_data: dict,
    feedback: list[str] | None = None,
    cv_id: int | None = None,
    max_depth: int | None = None,
) -> GapAnalysisResult:
    """Analyze gaps from ready data (no database and no LLM calls)."""

    user_skills = build_user_skills(extracted_data)

    if not user_skills:
        raise ValueError("No skills were found in this CV.")

    result = analyze_gaps(
        job=job,
        user_skills=user_skills,
        experience=extracted_data.get("experience") or [],
        feedback=feedback,
        cv_id=cv_id,
    )

    result.root_cause_hypotheses = build_root_cause_hypotheses(
        result.skill_gaps,
        max_depth=max_depth,
    )

    return result


def analyze_job_gap(
    cv_id: int,
    job_description: str,
    feedback: list[str] | None = None,
    max_depth: int | None = None,
) -> GapAnalysisResult:
    """Full pipeline: stored CV + job description -> gap analysis."""

    from module1.database import get_cv
    from module4.job_extractor import extract_job_requirements

    cv = get_cv(cv_id)

    if cv is None:
        raise ValueError(f"CV with ID {cv_id} was not found.")

    job = extract_job_requirements(job_description)

    return run_gap_analysis(
        job=job,
        extracted_data=cv.get("extracted_data", {}),
        feedback=feedback,
        cv_id=cv_id,
        max_depth=max_depth,
    )