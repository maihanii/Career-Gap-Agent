"""All Pydantic contracts of the roadmap module.

Inputs  : ValidatedGap, PrerequisiteEdge, Resource, UserConstraints, ReassessmentResult
Outputs : Roadmap (-> Phase -> RoadmapItem)
These are the models the three teams must agree on.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, model_validator

from .config import DEFAULT_HOURS_PER_WEEK, DEFAULT_WEEKS_PER_PHASE

Level = Literal["none", "beginner", "intermediate", "advanced"]
LEVEL_ORDER: Dict[str, int] = {"none": 0, "beginner": 1, "intermediate": 2, "advanced": 3}
Status = Literal["todo", "in_progress", "done"]
Importance = Literal["required", "preferred"]
GapType = Literal["missing", "weak"]  # missing = never used, weak = used but poorly


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
class ValidatedGap(BaseModel):
    """A gap that was confirmed by the Job Gap + Hidden Gap + Assessment stage."""
    skill: str
    current_level: Level = "none"
    target_level: Level
    severity: float = Field(0.5, ge=0, le=1)
    importance: Importance = "required"
    confidence: float = Field(1.0, ge=0, le=1)
    gap_type: GapType = "missing"
    evidence: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _target_above_current(self):
        if LEVEL_ORDER[self.target_level] <= LEVEL_ORDER[self.current_level]:
            raise ValueError(
                f"target_level ({self.target_level}) must be above "
                f"current_level ({self.current_level}) for skill '{self.skill}'"
            )
        return self


class PrerequisiteEdge(BaseModel):
    """`skill` requires `prerequisite` (edge from the Neo4j Knowledge Graph)."""
    skill: str
    prerequisite: str


class Resource(BaseModel):
    """A learning resource returned by the RAG."""
    id: str
    skill: str
    title: str
    url: Optional[str] = None
    provider: str = "unknown"
    level: Level = "beginner"
    est_hours: float = Field(5.0, gt=0)
    type: Literal["course", "video", "article", "book", "project", "docs"] = "course"


class UserConstraints(BaseModel):
    hours_per_week: float = Field(DEFAULT_HOURS_PER_WEEK, gt=0)
    weeks_per_phase: int = Field(DEFAULT_WEEKS_PER_PHASE, ge=1)
    max_weeks: Optional[int] = Field(None, ge=1)  # deadline, if any


class SkillUpdate(BaseModel):
    skill: str
    new_level: Level


class ReassessmentResult(BaseModel):
    """What Progress & Reassessment sends back to the Roadmap Agent."""
    skill_updates: List[SkillUpdate] = Field(default_factory=list)
    new_gaps: List[ValidatedGap] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Outputs
# --------------------------------------------------------------------------- #
class RoadmapItem(BaseModel):
    skill: str
    reason: str
    is_prerequisite: bool = False
    importance: Optional[Importance] = None
    current_level: Level = "none"
    target_level: Level
    priority: float = 0.0
    depends_on: List[str] = Field(default_factory=list)
    resources: List[Resource] = Field(default_factory=list)
    needs_resources: bool = False
    est_hours: float = 0.0
    status: Status = "todo"


class Phase(BaseModel):
    order: int
    title: str
    items: List[RoadmapItem]
    est_hours: float
    start_week: int
    end_week: int
    checkpoint: str


class Roadmap(BaseModel):
    user_id: str
    target_career: str
    version: int = 1
    phases: List[Phase] = Field(default_factory=list)
    total_hours: float = 0.0
    total_weeks: int = 0
    completed_skills: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    # Snapshots so a replan is self-contained (no need to re-run upstream modules)
    gaps_snapshot: List[ValidatedGap] = Field(default_factory=list)
    known_skills_snapshot: Dict[str, Level] = Field(default_factory=dict)
    constraints: UserConstraints = Field(default_factory=UserConstraints)

    def all_items(self) -> List[RoadmapItem]:
        return [item for phase in self.phases for item in phase.items]


# --------------------------------------------------------------------------- #
# Internal (not part of the API contract)
# --------------------------------------------------------------------------- #
@dataclass
class PlanNode:
    """Working object used while building the plan."""
    skill: str
    key: str
    current_level: str
    target_level: str
    is_prerequisite: bool
    gap: Optional[ValidatedGap] = None
    prerequisites: set = field(default_factory=set)     # keys this node depends on
    required_by: list = field(default_factory=list)     # display names that depend on it
    priority: float = 0.0
    resources: list = field(default_factory=list)
    est_hours: float = 0.0
    reason: str = ""
