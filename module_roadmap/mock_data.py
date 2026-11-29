"""Fake data so the module runs without the other teams. All resources are MOCK."""
from __future__ import annotations

from .graph_provider import MockGraphProvider
from .resource_provider import MockResourceProvider
from .schemas import Resource, ValidatedGap


def _r(skill: str, n: int, level: str, hours: float, kind: str = "course") -> Resource:
    slug = skill.lower().replace(" ", "-")
    return Resource(id=f"{slug}-{n}", skill=skill, title=f"[MOCK] {skill} - {level}",
                    url=f"https://example.com/{slug}/{n}", provider="mock",
                    level=level, est_hours=hours, type=kind)


MOCK_GRAPH = MockGraphProvider({
    "Statistics": ["Descriptive Statistics"],
    "A/B Testing": ["Statistics"],
    "Data Visualization": ["Pandas"],
    "Pandas": ["Python"],
})

MOCK_RESOURCES = MockResourceProvider({
    "SQL": [_r("SQL", 1, "beginner", 8), _r("SQL", 2, "intermediate", 12),
            _r("SQL", 3, "advanced", 10), _r("SQL", 4, "intermediate", 6, "video")],
    "Pandas": [_r("Pandas", 1, "beginner", 6), _r("Pandas", 2, "intermediate", 10)],
    "Data Visualization": [_r("Data Visualization", 1, "beginner", 5),
                           _r("Data Visualization", 2, "intermediate", 8)],
    "Statistics": [_r("Statistics", 1, "beginner", 8), _r("Statistics", 2, "intermediate", 10)],
    "Descriptive Statistics": [_r("Descriptive Statistics", 1, "beginner", 4)],
    "A/B Testing": [_r("A/B Testing", 1, "beginner", 5, "article")],
    # "Python" intentionally empty -> shows the 'no resources' warning if it's needed
})

MOCK_GAPS = [
    ValidatedGap(skill="SQL", current_level="beginner", target_level="advanced", severity=0.8,
                 importance="required", gap_type="weak",
                 evidence=["Failed 3/4 window-function questions in the assessment."]),
    ValidatedGap(skill="Pandas", current_level="none", target_level="intermediate", severity=0.7,
                 importance="required", gap_type="missing"),
    ValidatedGap(skill="Data Visualization", current_level="none", target_level="intermediate",
                 severity=0.6, importance="required", gap_type="missing"),
    ValidatedGap(skill="Statistics", current_level="none", target_level="intermediate",
                 severity=0.6, importance="required", gap_type="missing"),
    ValidatedGap(skill="A/B Testing", current_level="none", target_level="beginner",
                 severity=0.4, importance="preferred", gap_type="missing"),
]

MOCK_KNOWN_SKILLS = {"Python": "intermediate"}
