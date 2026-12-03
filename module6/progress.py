"""Progress tracking and re-planning (used by Progress & Reassessment).

- mark items as todo / in_progress / done, and see what to learn next,
- after a reassessment, build a new roadmap version.
  Finished work stays finished, unless the reassessment shows it is still weak.
"""

from collections.abc import Callable
import networkx as nx
from module3.graph_store import get_graph
from module6.dependency import gap_key, to_key
from module6.resources import ResourceCatalog
from module6.roadmap_agent import generate_roadmap
from module6.schemas import (
    LEVEL_ORDER,
    ReassessmentResult,
    Roadmap,
    RoadmapItem,
    Status,
)
from RAG_module7.schemas import UserMemory, MemoryEvent
from RAG_module7.memory_store import (
    get_memory,
    save_memory,
    add_memory_event,
)
from datetime import datetime, timezone
from sqlalchemy.orm import Session
from module1.database import get_engine

STATUS_WEIGHT = {"todo": 0.0, "in_progress": 0.5, "done": 1.0}


def find_item(roadmap: Roadmap, skill: str) -> RoadmapItem | None:
    """Find an item by its key (concept id) or by its skill name."""

    wanted = skill.strip().casefold()

    for item in roadmap.all_items():
        if item.key.casefold() == wanted or item.skill.casefold() == wanted:
            return item

    return None



def mark_progress(
    roadmap: Roadmap,
    skill: str,
    status: Status,
    session: Session | None = None,
) -> bool:
    """Set the status of one roadmap item and record it in memory.

    Returns False if the skill is not in the roadmap.
    """

    item = find_item(roadmap, skill)

    if item is None:
        return False

    item.status = status

    if status == "done":
        if item.skill not in roadmap.completed_skills:
            roadmap.completed_skills.append(item.skill)
    else:
        roadmap.completed_skills = [
            completed_skill
            for completed_skill in roadmap.completed_skills
            if completed_skill.casefold() != item.skill.casefold()
        ]

    # Save memory only when the roadmap belongs to a CV.
    if roadmap.cv_id is not None:
        memory = get_memory(roadmap.cv_id) or UserMemory(
            cv_id=roadmap.cv_id,
            target_career=roadmap.target_career,
        )

        # added_to_skills: True only if the roadmap (not the CV) added this skill
        # to current_skills, so undoing it never removes a skill the CV shows.
        added = memory.roadmap_progress.get(item.key, {}).get("added_to_skills", False)
        known = {skill.casefold() for skill in memory.current_skills}

        if status == "done":
            if item.skill.casefold() not in known:
                memory.current_skills.append(item.skill)
                added = True

        elif added:
            memory.current_skills = [
                current
                for current in memory.current_skills
                if current.casefold() != item.skill.casefold()
            ]
            added = False

        memory.roadmap_progress[item.key] = {
            "skill": item.skill,
            "status": status,
            "target_level": item.target_level,
            "added_to_skills": added,
        }

        memory.updated_at = datetime.now(timezone.utc)

        event_type = {
            "todo": "skill_reset",
            "in_progress": "skill_started",
            "done": "skill_completed",
        }[status]

        event = MemoryEvent(
            cv_id=roadmap.cv_id,
            event_type=event_type,
            details={"skill": item.skill, "status": status},
        )

        if session is not None:
            save_memory(memory, session)
            add_memory_event(event, session)
        else:
            with Session(get_engine()) as db_session:
                save_memory(memory, db_session)
                add_memory_event(event, db_session)
                db_session.commit()

    return True


def completion_percent(roadmap: Roadmap) -> float:
    """Hours-weighted completion (done = full, in_progress = half)."""

    items = roadmap.all_items()
    total = sum(item.est_hours for item in items)

    if total == 0:
        return 100.0 if roadmap.completed_skills else 0.0

    done = sum(item.est_hours * STATUS_WEIGHT[item.status] for item in items)

    return round(100 * done / total, 1)


def next_up(roadmap: Roadmap) -> RoadmapItem | None:
    """First unfinished item whose prerequisites (inside the roadmap) are done."""

    items = roadmap.all_items()
    done = {item.key for item in items if item.status == "done"}
    in_plan = {item.key for item in items}

    for item in items:
        if item.status == "done":
            continue

        pending = [
            key
            for key in item.depends_on
            if key in in_plan and key not in done
        ]

        if not pending:
            return item

    return None


def replan(
    roadmap: Roadmap,
    result: ReassessmentResult,
    graph: nx.DiGraph | None = None,
    catalog: ResourceCatalog | None = None,
    llm_call: Callable[[str], str] | None = None,
) -> Roadmap:
    """Build a new roadmap while preserving completed and in-progress work."""

    graph = graph if graph is not None else get_graph()

    gaps = {
        gap_key(graph, gap): gap.model_copy(deep=True)
        for gap in roadmap.gaps_snapshot
    }
    known = dict(roadmap.known_skills_snapshot)
    completed = list(roadmap.completed_skills)

    finished_keys = {
        item.key
        for item in roadmap.all_items()
        if item.status == "done"
    }

    def raise_known(key: str, level: str) -> None:
        if LEVEL_ORDER[level] > LEVEL_ORDER[known.get(key, "none")]:
            known[key] = level

    for item in roadmap.all_items():
        if item.status == "done":
            raise_known(item.key, item.target_level)

            if item.skill not in completed:
                completed.append(item.skill)

    for update in result.skill_updates:
        raise_known(to_key(graph, update.skill), update.new_level)

    for key in list(gaps):
        gap = gaps[key]
        level = known.get(key, "none")

        if LEVEL_ORDER[level] >= LEVEL_ORDER[gap.target_level]:
            del gaps[key]

            if gap.skill not in completed:
                completed.append(gap.skill)

        elif LEVEL_ORDER[level] > LEVEL_ORDER[gap.current_level]:
            gap.current_level = level

    for new_gap in result.new_gaps:
        key = gap_key(graph, new_gap)

        if key in finished_keys:
            # Marked done, but the reassessment shows it is still weak:
            # plan it again instead of trusting the "done" mark.
            reopened = {
                item.skill.casefold()
                for item in roadmap.all_items()
                if item.key == key
            } | {new_gap.skill.casefold()}

            completed = [
                skill for skill in completed if skill.casefold() not in reopened
            ]

        current = gaps.get(key)

        if current is None:
            gaps[key] = new_gap.model_copy(deep=True)
        else:
            merged = current.model_copy(deep=True)

            merged.severity = max(current.severity, new_gap.severity)
            merged.confidence = max(current.confidence, new_gap.confidence)

            merged.importance = (
                "required"
                if "required" in (current.importance, new_gap.importance)
                else "preferred"
            )

            merged.target_level = max(
                (current.target_level, new_gap.target_level),
                key=lambda level: LEVEL_ORDER[level],
            )

            merged.current_level = max(
                (current.current_level, new_gap.current_level),
                key=lambda level: LEVEL_ORDER[level],
            )

            merged.gap_type = (
                "weak"
                if "weak" in (current.gap_type, new_gap.gap_type)
                else "missing"
            )

            merged.evidence = list(
                dict.fromkeys(current.evidence + new_gap.evidence)
            )

            gaps[key] = merged

        known.pop(key, None)

    new_roadmap = generate_roadmap(
        gaps=list(gaps.values()),
        known_skills=known,
        cv_id=roadmap.cv_id,
        target_career=roadmap.target_career,
        constraints=roadmap.constraints,
        version=roadmap.version + 1,
        completed_skills=completed,
        graph=graph,
        catalog=catalog,
        llm_call=llm_call,
    )

    old_items = {
        item.key: item
        for item in roadmap.all_items()
    }

    for item in new_roadmap.all_items():
        old_item = old_items.get(item.key)

        if old_item and old_item.status == "in_progress":
            item.status = "in_progress"

    return new_roadmap