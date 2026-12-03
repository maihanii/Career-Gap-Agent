from pydantic import BaseModel, Field, computed_field, model_validator

from module4.schemas import GapStatus


class Question(BaseModel):
    """One multiple-choice question that tests one concept."""

    question_id: str
    concept_id: str
    text: str
    # At most 4 options: the verifier and the generator use the letters A-D.
    options: list[str] = Field(min_length=2, max_length=4)
    correct_index: int = Field(ge=0)
    difficulty: int = Field(default=1, ge=1, le=5)
    explanation: str = ""

    @model_validator(mode="after")
    def check_correct_index(self):
        if self.correct_index >= len(self.options):
            raise ValueError("correct_index is outside the options list.")

        cleaned = [option.strip().casefold() for option in self.options]

        if any(not option for option in cleaned):
            raise ValueError("Options must not be empty.")

        if len(set(cleaned)) != len(cleaned):
            raise ValueError("Options must be different from each other.")

        return self


class Answer(BaseModel):
    """What the user answered. chosen_index=None means "I don't know"."""

    question_id: str
    concept_id: str
    chosen_index: int | None = None
    is_correct: bool = False


def knowledge_confidence(asked: int, correct: int) -> float:
    """How confident we are that the user knows a concept, in percent.

    Smoothed so a few answers do not give 0% or 100%:
    no answers = 50%, 0/2 = 25%, 1/1 = 66.7%, 3/3 = 80%, 5/5 = 85.7%.
    """

    return round(100 * (correct + 1) / (asked + 2), 1)


class ConceptResult(BaseModel):
    """Running score for one concept during the assessment."""

    concept_id: str
    concept_name: str
    asked: int = 0
    correct: int = 0
    status: GapStatus = GapStatus.SUSPECTED

    @computed_field
    @property
    def confidence(self) -> float:
        return knowledge_confidence(self.asked, self.correct)


class AssessmentSession(BaseModel):
    cv_id: int | None = None
    queue: list[str] = Field(default_factory=list)
    answers: list[Answer] = Field(default_factory=list)
    results: dict[str, ConceptResult] = Field(default_factory=dict)
    finished: bool = False
    

class KnowledgeGap(BaseModel):
    """A prerequisite concept the assessment confirmed as weak."""

    concept_id: str
    concept_name: str
    explains: list[str] = Field(default_factory=list)
    asked: int = 0
    correct: int = 0

    @computed_field
    @property
    def confidence(self) -> float:
        return knowledge_confidence(self.asked, self.correct)


class AssessmentReport(BaseModel):
    cv_id: int | None = None
    questions_asked: int = 0
    knowledge_gaps: list[KnowledgeGap] = Field(default_factory=list)
    cleared_concepts: list[str] = Field(default_factory=list)
    untested_concepts: list[str] = Field(default_factory=list)