from pydantic import BaseModel, Field

class Concept(BaseModel):
    concept_id: str
    name: str
    description: str = ""
    category: str = "general"
    level: int = Field(default=1, ge=1, le=5)
    aliases: list[str] = Field(default_factory=list)

class Prerequisite(BaseModel):
    """Directed edge: `concept_id` requires `requires_id`."""

    concept_id: str
    requires_id: str
    strength: float = Field(default=1.0, ge=0, le=1)

class KnowledgeGraphData(BaseModel):
    concepts: list[Concept] = Field(default_factory=list)
    prerequisites: list[Prerequisite] = Field(default_factory=list)

class ConceptMatch(BaseModel):
    """Result of mapping free text (a skill name) to a graph concept."""

    query: str
    concept_id: str | None = None
    concept_name: str | None = None
    method: str = "none"  # "exact" | "alias" | "semantic" | "none"
    score: float = Field(default=0.0, ge=0, le=1)

class RootCauseCandidate(BaseModel):
    """A prerequisite concept that may explain a gap in `source_concept_id`.

    This is only a hypothesis from the graph. It becomes a validated gap
    only after assessment evidence exists.
    """

    source_concept_id: str
    concept_id: str
    concept_name: str
    depth: int = Field(ge=1)
    path: list[str] = Field(default_factory=list)  # concept ids, source -> candidate
    path_names: list[str] = Field(default_factory=list)