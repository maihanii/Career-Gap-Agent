from enum import Enum
from pydantic import BaseModel, Field

class GapStatus(str, Enum):
    POTENTIAL = "potential"
    CONFIRMED = "confirmed"
    SUSPECTED = "suspected"
    VALIDATED = "validated"
    REJECTED = "rejected"

class GapKind(str, Enum):
    """missing: the job asks for a skill the CV does not show.
    hidden: the CV shows the skill, but some prerequisites are not in the CV.
    """

    MISSING = "missing"
    HIDDEN = "hidden"

class EvidenceLevel(str, Enum):
    """How strongly the CV supports a skill (weakest to strongest)."""

    CLAIMED_ONLY = "claimed_only"
    TRAINED = "trained"
    USED_IN_PROJECT = "used_in_project"
    USED_IN_EXPERIENCE = "used_in_experience"


EVIDENCE_RANK = {
    EvidenceLevel.CLAIMED_ONLY: 0,
    EvidenceLevel.TRAINED: 1,
    EvidenceLevel.USED_IN_PROJECT: 2,
    EvidenceLevel.USED_IN_EXPERIENCE: 3,
}

class JobRequirements(BaseModel):
    job_title: str | None = None
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    technologies: list[str] = Field(default_factory=list)
    min_years_experience: float | None = Field(default=None, ge=0)
    education_requirements: list[str] = Field(default_factory=list)

class SkillEvidence(BaseModel):
    skill: str
    key: str
    concept_id: str | None = None
    level: EvidenceLevel = EvidenceLevel.CLAIMED_ONLY
    sources: list[str] = Field(default_factory=list)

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

class HypothesisCandidate(BaseModel):
    """A prerequisite that may explain a gap. Each one has its own status."""

    concept_id: str
    concept_name: str
    depth: int = Field(ge=1)
    path_names: list[str] = Field(default_factory=list)
    in_cv: bool = False
    status: GapStatus = GapStatus.SUSPECTED

class RootCauseHypothesis(BaseModel):
    gap_skill: str
    concept_id: str
    gap_kind: GapKind = GapKind.MISSING
    skill_evidence: EvidenceLevel | None = None
    status: GapStatus = GapStatus.SUSPECTED
    candidates: list[HypothesisCandidate] = Field(default_factory=list)

class GapAnalysisResult(BaseModel):
    cv_id: int | None = None
    job_title: str | None = None
    matched_skills: list[str] = Field(default_factory=list)
    skill_gaps: list[SkillGap] = Field(default_factory=list)
    experience_gap: ExperienceGap | None = None
    confirmed_reasons: list[str] = Field(default_factory=list)
    potential_factors: list[str] = Field(default_factory=list)
    skill_evidence: list[SkillEvidence] = Field(default_factory=list)
    skills_to_verify: list[str] = Field(default_factory=list)
    root_cause_hypotheses: list[RootCauseHypothesis] = Field(default_factory=list)