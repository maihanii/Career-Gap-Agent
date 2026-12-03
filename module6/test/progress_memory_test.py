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


def run(memory, status):
    with (
        patch("module6.progress.get_memory", return_value=memory),
        patch("module6.progress.save_memory") as save_memory,
        patch("module6.progress.add_memory_event") as add_event,
    ):
        assert mark_progress(make_roadmap(), "SQL", status, session=object())

    return save_memory.call_args.args[0], add_event.call_args.args[0]


def test_skill_learned_in_the_roadmap_is_added_then_removed_on_undo():
    memory = UserMemory(cv_id=7, current_skills=["Python"])

    saved, _ = run(memory, "done")
    assert saved.current_skills == ["Python", "SQL"]
    assert saved.roadmap_progress["sql"]["added_to_skills"] is True

    saved, event = run(saved, "todo")
    assert saved.current_skills == ["Python"]
    assert event.event_type == "skill_reset"


def test_undo_never_removes_a_skill_that_came_from_the_cv():
    memory = UserMemory(cv_id=7, current_skills=["Python", "SQL"])  # SQL is in the CV

    saved, _ = run(memory, "done")
    saved, _ = run(saved, "todo")

    assert saved.current_skills == ["Python", "SQL"]