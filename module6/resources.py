"""Load the learning-resource catalog and pick resources for each skill.

The catalog is data/resources.json. The RAG part of the project can fill
this file (or pass its own ResourceCatalog). Nothing is invented: a skill
with no resource gets estimated hours and needs_resources=True.
"""

import json
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field

from module6.schemas import LEVEL_ORDER, Resource

DATA_DIR = Path(__file__).resolve().parent / "data"
RESOURCES_PATH = DATA_DIR / "resources.json"


class ResourceCatalog(BaseModel):
    resources: list[Resource] = Field(default_factory=list)


def validate_catalog(data: ResourceCatalog) -> None:
    seen_ids = set()

    for resource in data.resources:
        if resource.resource_id in seen_ids:
            raise ValueError(f"Duplicate resource_id: {resource.resource_id}")
        seen_ids.add(resource.resource_id)


def load_catalog(path: str | Path = RESOURCES_PATH) -> ResourceCatalog:
    file_path = Path(path)

    if not file_path.is_file():
        raise FileNotFoundError(f"Resource catalog not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as file:
        raw = json.load(file)

    data = ResourceCatalog.model_validate(raw)
    validate_catalog(data)

    return data


@lru_cache(maxsize=1)
def get_catalog() -> ResourceCatalog:
    """Return the cached default catalog."""

    return load_catalog()


def get_resources(key: str, catalog: ResourceCatalog | None = None) -> list[Resource]:
    """All resources for one skill key (concept id)."""

    catalog = catalog if catalog is not None else get_catalog()

    return [r for r in catalog.resources if r.concept_id == key]


def select_resources(
    candidates: list[Resource],
    current_level: str,
    target_level: str,
    max_count: int,
) -> list[Resource]:
    """Pick up to `max_count` resources that cover current -> target, easiest first."""

    low = LEVEL_ORDER[current_level] + 1
    high = LEVEL_ORDER[target_level]

    def distance(resource: Resource) -> int:
        level = LEVEL_ORDER[resource.level]

        if low <= level <= high:
            return 0

        return min(abs(level - low), abs(level - high))

    seen = set()
    unique = []

    for resource in candidates:
        if resource.resource_id not in seen:
            seen.add(resource.resource_id)
            unique.append(resource)

    in_range = [r for r in unique if distance(r) == 0]
    pool = in_range or unique  # use out-of-range resources only if nothing fits

    best = sorted(pool, key=lambda r: (distance(r), LEVEL_ORDER[r.level], r.est_hours))
    best = best[:max_count]

    return sorted(best, key=lambda r: (LEVEL_ORDER[r.level], r.est_hours))