"""Re-plans after a reassessment. Finished work is never re-planned."""
from __future__ import annotations

from typing import Dict

from .roadmap_agent import RoadmapAgent
from .schemas import LEVEL_ORDER, ReassessmentResult, Roadmap
from .utils import normalize_skill


def replan(agent: RoadmapAgent, roadmap: Roadmap, result: ReassessmentResult) -> Roadmap:
    gaps = {normalize_skill(g.skill): g.model_copy() for g in roadmap.gaps_snapshot}
    known: Dict[str, str] = dict(roadmap.known_skills_snapshot)
    completed = list(roadmap.completed_skills)

    def raise_known(skill: str, level: str) -> None:
        key = next((k for k in known if normalize_skill(k) == normalize_skill(skill)), skill)
        if LEVEL_ORDER[level] > LEVEL_ORDER[known.get(key, "none")]:
            known[key] = level

    # 1) items the user already finished count as known at their target level
    for item in roadmap.all_items():
        if item.status == "done":
            raise_known(item.skill, item.target_level)
            if item.skill not in completed:
                completed.append(item.skill)

    # 2) fresh assessment results
    for update in result.skill_updates:
        raise_known(update.skill, update.new_level)

    # 3) drop gaps that are now closed, lift the starting level of the rest
    for key in list(gaps):
        gap = gaps[key]
        level = next((lvl for s, lvl in known.items() if normalize_skill(s) == key), "none")
        if LEVEL_ORDER[level] >= LEVEL_ORDER[gap.target_level]:
            del gaps[key]
            if gap.skill not in completed:
                completed.append(gap.skill)
        elif LEVEL_ORDER[level] > LEVEL_ORDER[gap.current_level]:
            gap.current_level = level

    # 4) brand-new gaps found by the reassessment
    for new_gap in result.new_gaps:
        gaps[normalize_skill(new_gap.skill)] = new_gap

    return agent.generate(
        user_id=roadmap.user_id,
        target_career=roadmap.target_career,
        gaps=list(gaps.values()),
        known_skills=known,
        constraints=roadmap.constraints,
        version=roadmap.version + 1,
        completed_skills=completed,
    )
