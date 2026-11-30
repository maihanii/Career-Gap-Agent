from typing import Literal

from pydantic import BaseModel, Field, model_validator

Level = Literal["none", "beginner", "intermediate", "advanced"]
LEVEL_ORDER: dict[str, int] = {"none": 0, "beginner": 1, "intermediate": 2, "advanced": 3}

Status = Literal["todo", "in_progress", "done"]
Importance = Literal["required", "preferred"]
GapType = Literal["missing", "weak"]  # missing = not in the CV, weak = the assessment showed it is weak


class ValidatedGap(BaseModel):
    """A gap with real evidence behind it (from module4 or module5)."""

    skill: str
    concept_id: str | None = None  # module3 concept, if the skill is in the graph
    current_level: Level = "none"
    target_level: Level
    severity: float = Field(default=0.5, ge=0, le=1)
    importance: Importance = "required"
    confidence: float = Field(default=1.0, ge=0, le=1)
    gap_type: GapType = "missing"
    evidence: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_levels(self):
        if LEVEL_ORDER[self.target_level] <= LEVEL_ORDER[self.current_level]:
            raise ValueError(
                f"target_level ({self.target_level}) must be above "
                f"current_level ({self.current_level}) for skill '{self.skill}'."
            )
        return self


class Resource(BaseModel):
    """One learning resource (course, video, article...)."""

    resource_id: str
    concept_id: str  # module3 concept id (or the skill key for skills outside the graph)
    title: str
    url: str | None = None
    provider: str = "unknown"
    level: Level = "beginner"
    est_hours: float = Field(default=5.0, gt=0)
    type: Literal["course", "video", "article", "book", "project", "docs"] = "course"


class UserConstraints(BaseModel):
    hours_per_week: float = Field(default=8.0, gt=0)
    weeks_per_phase: int = Field(default=2, ge=1)
    max_weeks: int | None = Field(default=None, ge=1)  # deadline, if any


class SkillUpdate(BaseModel):
    skill: str  # a skill name or a module3 concept id
    new_level: Level


class ReassessmentResult(BaseModel):
    """What a reassessment sends back to the roadmap."""

    skill_updates: list[SkillUpdate] = Field(default_factory=list)
    new_gaps: list[ValidatedGap] = Field(default_factory=list)


class PlanNode(BaseModel):
    """Working object used while building the plan (not part of the output)."""

    skill: str
    key: str  # concept id, or the normalized skill name outside the graph
    current_level: Level
    target_level: Level
    is_prerequisite: bool
    gap: ValidatedGap | None = None
    prerequisites: set[str] = Field(default_factory=set)  # keys this node depends on
    required_by: list[str] = Field(default_factory=list)  # names of skills that need it
    priority: float = 0.0
    resources: list[Resource] = Field(default_factory=list)
    est_hours: float = 0.0
    reason: str = ""


class RoadmapItem(BaseModel):
    skill: str
    key: str
    reason: str
    is_prerequisite: bool = False
    importance: Importance | None = None
    current_level: Level = "none"
    target_level: Level
    priority: float = 0.0
    depends_on: list[str] = Field(default_factory=list)  # keys of other items
    resources: list[Resource] = Field(default_factory=list)
    needs_resources: bool = False
    est_hours: float = 0.0
    status: Status = "todo"


class Phase(BaseModel):
    order: int
    title: str
    items: list[RoadmapItem]
    est_hours: float
    start_week: int
    end_week: int
    checkpoint: str


class Roadmap(BaseModel):
    cv_id: int | None = None
    target_career: str = ""
    version: int = 1
    phases: list[Phase] = Field(default_factory=list)
    total_hours: float = 0.0
    total_weeks: int = 0
    completed_skills: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    # Saved so a replan does not need to run module4 and module5 again.
    gaps_snapshot: list[ValidatedGap] = Field(default_factory=list)
    known_skills_snapshot: dict[str, Level] = Field(default_factory=dict)
    constraints: UserConstraints = Field(default_factory=UserConstraints)

    def all_items(self) -> list[RoadmapItem]:
        return [item for phase in self.phases for item in phase.items]