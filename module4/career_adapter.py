"""Turn a career from Career Discovery (module2) into job requirements."""

import json
from functools import lru_cache
from pathlib import Path

from module1.skill_normalizer import normalize_skills
from module3.graph_store import get_concept, get_graph
from module4.schemas import JobRequirements

ESCO_MAP_PATH = Path(__file__).resolve().parents[1] / "module2" / "data" / "esco_concept_map.json"


@lru_cache(maxsize=1)
def _esco_map() -> dict[str, str]:
    with ESCO_MAP_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)["map"]


def to_graph_vocabulary(names: list[str]) -> list[str]:
    """Rename ESCO phrases ("use databases") to graph concepts ("SQL").

    Unmapped phrases are kept as they are, so nothing is lost.
    """

    graph = get_graph()
    result = []

    for name in names:
        concept = get_concept(graph, _esco_map().get(name.strip().casefold(), ""))
        result.append(concept.name if concept else name)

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

    return JobRequirements(
        job_title=title,
        required_skills=normalize_skills(to_graph_vocabulary(required)),
        preferred_skills=normalize_skills(to_graph_vocabulary(preferred)),
        education_requirements=normalize_skills(
            list(_get(career, "relevant_education_fields") or [])
        ),
    )