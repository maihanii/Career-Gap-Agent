from pydantic import BaseModel, Field, model_validator

from module4.schemas import GapStatus


class Question(BaseModel):
    """One multiple-choice question that tests one concept."""

    question_id: str
    concept_id: str  # must match a concept in module3's graph
    text: str
    options: list[str] = Field(min_length=2)
    correct_index: int = Field(ge=0)
    difficulty: int = Field(default=1, ge=1, le=5)
    explanation: str = ""

    @model_validator(mode="after")
    def check_correct_index(self):
        if self.correct_index >= len(self.options):
            raise ValueError("correct_index is outside the options list.")
        return self


class Answer(BaseModel):
    """What the user answered. chosen_index=None means "I don't know"."""

    question_id: str
    concept_id: str
    chosen_index: int | None = None
    is_correct: bool = False


class ConceptResult(BaseModel):
    """Running score for one concept during the assessment."""

    concept_id: str
    concept_name: str
    asked: int = 0
    correct: int = 0
    status: GapStatus = GapStatus.SUSPECTED


class AssessmentSession(BaseModel):
    cv_id: int | None = None
    queue: list[str] = Field(default_factory=list)  # concept ids still to test
    answers: list[Answer] = Field(default_factory=list)
    results: dict[str, ConceptResult] = Field(default_factory=dict)
    finished: bool = False
    

class KnowledgeGap(BaseModel):
    """A prerequisite concept the assessment confirmed as weak."""

    concept_id: str
    concept_name: str
    explains: list[str] = Field(default_factory=list)  # the gap skills it explains
    asked: int = 0
    correct: int = 0


class AssessmentReport(BaseModel):
    cv_id: int | None = None
    questions_asked: int = 0
    knowledge_gaps: list[KnowledgeGap] = Field(default_factory=list)
    cleared_concepts: list[str] = Field(default_factory=list)
    untested_concepts: list[str] = Field(default_factory=list)