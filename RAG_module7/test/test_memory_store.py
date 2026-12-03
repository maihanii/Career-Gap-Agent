from RAG_module7.memory_store import get_memory, save_memory
from RAG_module7.schemas import UserMemory


def test_saved_memory_can_be_read_back():
    save_memory(UserMemory(cv_id=9997, target_career="Data Scientist", current_skills=["SQL"]))

    memory = get_memory(9997)

    assert memory is not None
    assert memory.target_career == "Data Scientist"
    assert memory.current_skills == ["SQL"]


def test_unknown_cv_has_no_memory():
    assert get_memory(123456) is None