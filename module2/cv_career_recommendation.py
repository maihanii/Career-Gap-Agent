"""Generate career recommendations from a user's stored CV."""

from module1.database import get_cv
from module2.schemas import UserSkills, CareerDiscoveryResponse
from module2.career_discovery_agent import discover_careers


def _clean_skills(values: list, field_name: str) -> list[str]:
    """Clean skill names and remove duplicates while preserving order."""

    if values is None:
        return []

    if not isinstance(values, list):
        raise ValueError(f"Invalid '{field_name}' format. Expected a list.")

    cleaned = []
    seen = set()

    for item in values:
        if not isinstance(item, str):
            continue

        skill = item.strip()

        if not skill:
            continue

        normalized = skill.casefold()

        if normalized not in seen:
            cleaned.append(skill)
            seen.add(normalized)

    return cleaned


def get_career_recommendations(
    cv_id: int,
    top_n: int = 5
) -> CareerDiscoveryResponse:
    """Retrieve a stored CV and generate career recommendations."""

    cv = get_cv(cv_id)

    if cv is None:
        raise ValueError(f"CV with ID {cv_id} was not found.")

    extracted_data = cv.get("extracted_data", {})

    if not isinstance(extracted_data, dict):
        raise ValueError("Invalid extracted CV data.")

    all_skills = _clean_skills(
        extracted_data.get("all_skills", []),
        "all_skills"
    )
    skills_section = _clean_skills(
        extracted_data.get("skills", []),
        "skills"
    )

    existing_skills = {skill.casefold() for skill in all_skills}

    for skill in skills_section:
        if skill.casefold() not in existing_skills:
            all_skills.append(skill)
            existing_skills.add(skill.casefold())

    if not all_skills:
        raise ValueError("No skills were found in this CV.")

    user = UserSkills(
        cv_id=cv_id,
        skills=all_skills,
        professional_summary=extracted_data.get("professional_summary"),
        education=extracted_data.get("education") or [],
        experience=extracted_data.get("experience") or [],
        projects=extracted_data.get("projects") or [],
        courses_and_trainings=extracted_data.get(
            "courses_and_trainings"
        ) or [],
        certifications=extracted_data.get("certifications") or []
    )

    return discover_careers(user=user, top_n=top_n)
