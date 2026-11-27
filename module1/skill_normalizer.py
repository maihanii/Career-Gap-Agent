import re
import unicodedata

GENERIC_SKILLS = {
    "communication",
    "use communication techniques",
    "problem solving",
    "create solutions to problems",
    "teamwork",
    "manage teamwork",
    "team leadership",
    "lead a team",
    "leadership",
}

def normalize_text(text: str) -> str:
    """Clean text and standardize its Unicode representation."""

    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def normalize_skill(skill: str) -> str:
    """
    Apply basic text normalization to a skill.

    This function does not infer semantic relationships
    or replace one skill with another.
    """

    return normalize_text(skill)


def normalize_skills(skills: list[str]) -> list[str]:
    """Normalize skills and remove duplicates."""

    if not isinstance(skills, list):
        return []

    normalized_skills = []
    seen = set()

    for skill in skills:
        normalized = normalize_skill(skill)

        if not normalized:
            continue

        key = normalized.casefold()

        if key not in seen:
            normalized_skills.append(normalized)
            seen.add(key)

    return normalized_skills


def is_generic_skill(skill: str) -> bool:
    """Check whether a skill is a general soft skill."""

    if not isinstance(skill, str):
        return False

    normalized = normalize_skill(skill).casefold()

    return normalized in GENERIC_SKILLS
