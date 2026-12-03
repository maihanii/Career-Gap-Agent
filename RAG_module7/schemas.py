from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

MemoryEventType = Literal[
    "career_selected",
    "assessment_completed",
    "skill_started",
    "skill_completed",
    "skill_reset",
    "roadmap_created",
    "roadmap_updated",
    "reassessment_completed",
]

class UserMemory(BaseModel):
    cv_id: int
    target_career: str | None = None
    current_skills: list[str] = Field(default_factory=list)
    knowledge_gaps: list[str] = Field(default_factory=list)
    assessment_summary: dict[str, Any] = Field(default_factory=dict)
    roadmap_progress: dict[str, Any] = Field(default_factory=dict)
    learning_preferences: dict[str, Any] = Field(default_factory=dict)
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

class MemoryEvent(BaseModel):
    cv_id: int
    event_type: MemoryEventType
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

class RetrievedDocument(BaseModel):
    title: str
    content: str
    source: str
    metadata: dict[str, Any] = Field(default_factory=dict)

class RAGResponse(BaseModel):
    question: str
    answer: str
    sources: list[RetrievedDocument] = Field(default_factory=list)