"""Turn a career from Career Discovery (module2) into job requirements."""

import json
from functools import lru_cache
from pathlib import Path

from module1.skill_normalizer import normalize_skills
from module3.concept_resolver import resolve_concept
from module3.graph_store import get_concept, get_graph
from module4.schemas import JobRequirements

ESCO_MAP_PATH = Path(__file__).resolve().parents[1] / "module2" / "data" / "esco_concept_map.json"


@lru_cache(maxsize=1)
def _esco_map() -> dict[str, str]:
    with ESCO_MAP_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)["map"]


def to_graph_vocabulary(names: list[str]) -> list[str]:
    """Keep only requirements that are knowledge-graph concepts, named as in the graph.

    ESCO phrases are mapped first ("use databases" -> "SQL"), then exact
    names and aliases are checked. Everything else is dropped: long ESCO
    duties like "interpret current data" never appear word for word in a CV,
    so keeping them would turn almost every requirement into a fake gap.
    """

    graph = get_graph()
    result = []

    for name in names:
        if not isinstance(name, str) or not name.strip():
            continue

        concept = get_concept(graph, _esco_map().get(name.strip().casefold(), ""))

        if concept is None:
            match = resolve_concept(graph, name)  # exact name or alias only
            concept = get_concept(graph, match.concept_id) if match.concept_id else None

        if concept is not None:
            result.append(concept.name)

    return result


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

    required_skills = normalize_skills(to_graph_vocabulary(required))
    required_keys = {skill.casefold() for skill in required_skills}

    preferred_skills = [
        skill
        for skill in normalize_skills(to_graph_vocabulary(preferred))
        if skill.casefold() not in required_keys
    ]

    if not required_skills and not preferred_skills:
        raise ValueError(
            f"'{title}' is outside the current knowledge graph "
            "(no requirement maps to a known concept), so it cannot be assessed yet."
        )

    return JobRequirements(
        job_title=title,
        required_skills=required_skills,
        preferred_skills=preferred_skills,
        education_requirements=normalize_skills(
            list(_get(career, "relevant_education_fields") or [])
        ),
    )