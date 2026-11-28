from enum import Enum
from pydantic import BaseModel, Field
from module3.schemas import RootCauseCandidate

class GapStatus(str, Enum):
    POTENTIAL = "potential"
    CONFIRMED = "confirmed"
    SUSPECTED = "suspected"
    VALIDATED = "validated"
    REJECTED = "rejected"

class JobRequirements(BaseModel):
    job_title: str | None = None
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    technologies: list[str] = Field(default_factory=list)
    min_years_experience: float | None = Field(default=None, ge=0)
    education_requirements: list[str] = Field(default_factory=list)

class SkillGap(BaseModel):
    skill: str
    requirement_type: str = "required"
    status: GapStatus = GapStatus.POTENTIAL
    concept_id: str | None = None
    evidence: list[str] = Field(default_factory=list)

class ExperienceGap(BaseModel):
    required_years: float = Field(ge=0)
    user_years: float | None = Field(default=None, ge=0)
    status: GapStatus = GapStatus.POTENTIAL

class RootCauseHypothesis(BaseModel):
    gap_skill: str
    concept_id: str
    status: GapStatus = GapStatus.SUSPECTED
    candidates: list[RootCauseCandidate] = Field(default_factory=list)

class GapAnalysisResult(BaseModel):
    cv_id: int | None = None
    job_title: str | None = None
    matched_skills: list[str] = Field(default_factory=list)
    skill_gaps: list[SkillGap] = Field(default_factory=list)
    experience_gap: ExperienceGap | None = None
    confirmed_reasons: list[str] = Field(default_factory=list)
    potential_factors: list[str] = Field(default_factory=list)
    root_cause_hypotheses: list[RootCauseHypothesis] = Field(default_factory=list)