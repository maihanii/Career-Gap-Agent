"""Progress tracking helpers (used by Progress & Reassessment)."""
from __future__ import annotations

from typing import Optional

from .schemas import Roadmap, RoadmapItem
from .utils import normalize_skill


def mark_progress(roadmap: Roadmap, skill: str, status: str) -> bool:
    """Set the status of one skill. Returns False if the skill is not in the roadmap."""
    key = normalize_skill(skill)
    for item in roadmap.all_items():
        if normalize_skill(item.skill) == key:
            item.status = status
            return True
    return False


def completion_percent(roadmap: Roadmap) -> float:
    """Hours-weighted completion (done = full, in_progress = half)."""
    items = roadmap.all_items()
    total = sum(i.est_hours for i in items)
    if total == 0:
        return 100.0 if roadmap.completed_skills else 0.0
    weight = {"todo": 0.0, "in_progress": 0.5, "done": 1.0}
    return round(100 * sum(i.est_hours * weight[i.status] for i in items) / total, 1)


def next_up(roadmap: Roadmap) -> Optional[RoadmapItem]:
    """First unfinished item whose prerequisites (inside the roadmap) are done."""
    done = {normalize_skill(i.skill) for i in roadmap.all_items() if i.status == "done"}
    in_plan = {normalize_skill(i.skill) for i in roadmap.all_items()}
    for item in roadmap.all_items():
        if item.status == "done":
            continue
        pending = [d for d in item.depends_on
                   if normalize_skill(d) in in_plan and normalize_skill(d) not in done]
        if not pending:
            return item
    return None
