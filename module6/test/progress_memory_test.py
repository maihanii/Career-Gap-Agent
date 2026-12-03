from unittest.mock import patch

from module6.progress import mark_progress
from module6.schemas import Phase, Roadmap, RoadmapItem
from RAG_module7.schemas import UserMemory


def make_roadmap():
    item = RoadmapItem(skill="SQL", key="sql", reason="x", target_level="intermediate",
                       status="done")
    phase = Phase(order=1, title="p", items=[item], est_hours=10,
                  start_week=1, end_week=2, checkpoint="c")
    return Roadmap(cv_id=7, target_career="Data Analyst", phases=[phase],
                   completed_skills=["SQL"])


def test_undoing_a_skill_removes_it_from_memory():
    memory = UserMemory(cv_id=7, current_skills=["Python", "SQL"])

    with (
        patch("module6.progress.get_memory", return_value=memory),
        patch("module6.progress.save_memory") as save_memory,
        patch("module6.progress.add_memory_event") as add_event,
    ):
        assert mark_progress(make_roadmap(), "SQL", "todo", session=object())

    assert save_memory.call_args.args[0].current_skills == ["Python"]
    assert add_event.call_args.args[0].event_type == "skill_reset"