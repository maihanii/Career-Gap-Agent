"""Learning-resource access (Team 2 / Member 4's RAG) + resource selection."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Protocol

from .schemas import LEVEL_ORDER, Resource
from .utils import normalize_skill


class ResourceProvider(Protocol):
    def get_resources(self, skill: str, level: str, k: int = 8) -> List[Resource]:
        """Top-k candidate resources for `skill` aimed around `level`."""
        ...


class MockResourceProvider:
    def __init__(self, catalog: Dict[str, List[Resource]]):
        self._catalog = {normalize_skill(k): v for k, v in catalog.items()}

    def get_resources(self, skill: str, level: str, k: int = 8) -> List[Resource]:
        return list(self._catalog.get(normalize_skill(skill), []))[:k]


class RAGResourceProvider:
    """Adapter around the real RAG retriever.

    `retriever(query, k)` must return a list of dicts with at least
    id/title (+ optional url, provider, level, est_hours, type).
    """

    def __init__(self, retriever: Callable[[str, int], List[Dict[str, Any]]]):
        self._retriever = retriever

    def get_resources(self, skill: str, level: str, k: int = 8) -> List[Resource]:
        docs = self._retriever(f"{skill} {level} course", k)
        resources: List[Resource] = []
        for i, doc in enumerate(docs):
            try:
                resources.append(Resource.model_validate({
                    "id": str(doc.get("id", f"{normalize_skill(skill)}-{i}")),
                    "skill": skill,
                    "title": doc["title"],
                    "url": doc.get("url"),
                    "provider": doc.get("provider", "unknown"),
                    "level": doc.get("level", "beginner"),
                    "est_hours": doc.get("est_hours") or 5.0,
                    "type": doc.get("type", "course"),
                }))
            except Exception:
                continue  # skip malformed documents instead of failing the whole plan
        return resources


def select_resources(candidates: List[Resource], current_level: str,
                     target_level: str, max_n: int) -> List[Resource]:
    """Pick up to `max_n` resources that cover current -> target, in learning order."""
    low, high = LEVEL_ORDER[current_level] + 1, LEVEL_ORDER[target_level]

    def distance(r: Resource) -> int:
        lvl = LEVEL_ORDER[r.level]
        return 0 if low <= lvl <= high else min(abs(lvl - low), abs(lvl - high))

    seen, unique = set(), []
    for r in candidates:
        if r.id not in seen:
            seen.add(r.id)
            unique.append(r)
    in_range = [r for r in unique if distance(r) == 0]
    pool = in_range or unique  # only fall back to out-of-range resources if nothing fits
    best = sorted(pool, key=lambda r: (distance(r), LEVEL_ORDER[r.level], r.est_hours))[:max_n]
    return sorted(best, key=lambda r: (LEVEL_ORDER[r.level], r.est_hours))
