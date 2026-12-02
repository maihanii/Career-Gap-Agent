from RAG_module7.schemas import UserMemory
from RAG_module7.memory_store import get_memory, save_memory
from datetime import datetime, timezone

def update_memory(
    cv_id: int,
    target_career: str | None = None,
    current_skills: list[str] | None = None,
    knowledge_gaps: list[str] | None = None,
) -> UserMemory:
    memory = get_memory(cv_id)

    if memory is None:
        memory = UserMemory(cv_id=cv_id)

    if target_career is not None:
        memory.target_career = target_career

    if current_skills is not None:
        memory.current_skills = current_skills

    if knowledge_gaps is not None:
        memory.knowledge_gaps = knowledge_gaps

    memory.updated_at = datetime.now(timezone.utc)
    
    save_memory(memory)
    return memory


def retrieve_memory(cv_id: int) -> UserMemory | None:
    return get_memory(cv_id)