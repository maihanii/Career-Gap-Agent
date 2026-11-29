"""Turn a career from Career Discovery (module2) into job requirements."""

from module1.skill_normalizer import normalize_skills
from module4.schemas import JobRequirements


def _get(career, key, default=None):
    """Read a field from a CareerSchema object or a plain dict."""

    if isinstance(career, dict):
        return career.get(key, default)

    return getattr(career, key, default)


def _skill_name(item) -> str | None:
    """Required skills can be plain strings or {name, weight} objects."""

    if isinstance(item, str):
        return item

    name = _get(item, "name")

    return name if isinstance(name, str) else None


def job_from_career(career) -> JobRequirements:
    """Build JobRequirements from a CareerSchema object or a career dict."""

    title = _get(career, "title") if career is not None else None

    if not title:
        raise ValueError("The career has no title.")

    required = [
        name
        for name in (_skill_name(item) for item in _get(career, "required_skills") or [])
        if name
    ]
    required += list(_get(career, "required_knowledge") or [])

    preferred = list(_get(career, "optional_skills") or [])
    preferred += list(_get(career, "optional_knowledge") or [])

    return JobRequirements(
        job_title=title,
        required_skills=normalize_skills(required),
        preferred_skills=normalize_skills(preferred),
        education_requirements=normalize_skills(
            list(_get(career, "relevant_education_fields") or [])
        ),
    )