
from RAG_module7.memory_agent import update_memory, retrieve_memory


def test_update_memory_creates_new_memory():
    memory = update_memory(
        cv_id=9999,
        target_career="Data Scientist",
        current_skills=["Python", "SQL"],
        knowledge_gaps=["Statistics"],
    )

    assert memory.cv_id == 9999
    assert memory.target_career == "Data Scientist"
    assert memory.current_skills == ["Python", "SQL"]
    assert memory.knowledge_gaps == ["Statistics"]


def test_update_memory_preserves_existing_data():
    update_memory(
        cv_id=9998,
        target_career="Data Scientist",
        current_skills=["Python", "SQL"],
        knowledge_gaps=["Statistics"],
    )

    memory = update_memory(
        cv_id=9998,
        current_skills=["Python", "SQL", "Pandas"],
    )

    assert memory.target_career == "Data Scientist"
    assert memory.current_skills == ["Python", "SQL", "Pandas"]
    assert memory.knowledge_gaps == ["Statistics"]


def test_retrieve_memory_returns_saved_memory():
    update_memory(
        cv_id=9997,
        target_career="Data Scientist",
    )

    memory = retrieve_memory(9997)

    assert memory is not None
    assert memory.cv_id == 9997
    assert memory.target_career == "Data Scientist"
