"""Gap Agent: job analysis and hidden knowledge gap detection in one agent.

Flow:
1. Extract the job's requirements.
2. Measure how strongly the CV supports each skill (claimed vs used).
3. Compare the job with the CV and find the missing skills.
4. Record rejection feedback honestly (confirmed vs potential).
5. Ask the knowledge graph for suspected root causes:
   - prerequisites of missing skills,
   - prerequisites of matched skills that the CV never shows (hidden gaps).

Root causes stay "suspected" until assessment evidence exists.
"""

from module1.skill_normalizer import normalize_skills
from module3.graph_store import get_graph
from module4.evidence import build_skill_evidence
from module4.gap_analyzer import analyze_gaps
from module4.root_cause import (
    build_hidden_gap_hypotheses,
    build_root_cause_hypotheses,
    find_skills_to_verify,
)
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

    graph = get_graph()
    evidence = build_skill_evidence(extracted_data, graph)

    result = analyze_gaps(
        job=job,
        user_skills=user_skills,
        experience=extracted_data.get("experience") or [],
        feedback=feedback,
        cv_id=cv_id,
        graph=graph,
    )

    result.skill_evidence = sorted(evidence.values(), key=lambda e: e.skill.casefold())
    result.skills_to_verify = find_skills_to_verify(
        result.matched_skills, evidence, graph
    )

    result.root_cause_hypotheses = build_root_cause_hypotheses(
        result.skill_gaps,
        graph=graph,
        max_depth=max_depth,
        known_keys=set(evidence),
    ) + build_hidden_gap_hypotheses(
        result.matched_skills,
        evidence,
        graph=graph,
        max_depth=max_depth,
    )

    return result


def _load_extracted_data(cv_id: int) -> dict:
    from module1.database import get_cv

    cv = get_cv(cv_id)

    if cv is None:
        raise ValueError(f"CV with ID {cv_id} was not found.")

    return cv.get("extracted_data", {})


def analyze_job_gap(
    cv_id: int,
    job_description: str,
    feedback: list[str] | None = None,
    max_depth: int | None = None,
) -> GapAnalysisResult:
    """Full pipeline: stored CV + job description -> gap analysis."""

    from module4.job_extractor import extract_job_requirements

    extracted_data = _load_extracted_data(cv_id)
    job = extract_job_requirements(job_description)

    return run_gap_analysis(
        job=job,
        extracted_data=extracted_data,
        feedback=feedback,
        cv_id=cv_id,
        max_depth=max_depth,
    )

def analyze_career_gap(
    cv_id: int,
    career,
    max_depth: int | None = None,
) -> GapAnalysisResult:
    """Full pipeline: stored CV + a career chosen in Career Discovery."""

    from module4.career_adapter import job_from_career

    extracted_data = _load_extracted_data(cv_id)

    return run_gap_analysis(
        job=job_from_career(career),
        extracted_data=extracted_data,
        cv_id=cv_id,
        max_depth=max_depth,
    )