"""Roadmap Agent: turn validated gaps into an ordered, time-boxed learning plan.

Flow:
1. Keep only validated gaps and merge duplicates.
2. Add every missing prerequisite from the knowledge graph (module3).
3. Give each skill a priority and order them (prerequisites first).
4. Attach learning resources (or estimate the hours if there are none).
5. Write a reason for each item.
6. Group the items into phases and build the Roadmap.

Each step is its own function, so a multi-agent graph can run them one by one.
"""

import json
import math
from collections.abc import Callable

import networkx as nx

from module3.graph_store import get_graph
from module6.dependency import (
    build_plan_nodes,
    compute_priorities,
    gap_key,
    order_nodes,
    to_key,
)
from module6.resources import ResourceCatalog, get_resources, select_resources
from module6.schemas import (
    LEVEL_ORDER,
    Phase,
    PlanNode,
    Roadmap,
    RoadmapItem,
    UserConstraints,
    ValidatedGap,
)

MIN_CONFIDENCE = 0.5  # gaps below this are not "validated" and are skipped
HOURS_PER_LEVEL_STEP = 15.0  # estimate when a skill has no resources
MAX_RESOURCES_PER_SKILL = 3


# ---------------------------------------------------------------------------
# Reasons (the plan itself never depends on the LLM)
# ---------------------------------------------------------------------------


def explain_item(node: PlanNode) -> str:
    """Deterministic explanation (no LLM)."""

    if node.is_prerequisite:
        needed = ", ".join(node.required_by) or "later skills"
        return f"Prerequisite for {needed}. Build this foundation first."

    gap = node.gap

    if gap.gap_type == "missing":
        kind = "Not shown in your CV"
    else:
        kind = "The assessment showed this is weak"

    text = (
        f"{kind}: you are at '{node.current_level}' and the target needs "
        f"'{node.target_level}' ({gap.importance})."
    )

    if gap.evidence:
        text += " " + " ".join(gap.evidence)

    if node.required_by:
        text += f" It also unlocks: {', '.join(node.required_by)}."

    return text


def explain_item_with_llm(node: PlanNode, llm_call: Callable[[str], str]) -> str:
    """Let an LLM phrase the reason using ONLY our facts. Falls back to the template."""

    facts = {
        "skill": node.skill,
        "is_prerequisite": node.is_prerequisite,
        "current_level": node.current_level,
        "target_level": node.target_level,
        "required_by": node.required_by,
        "gap_type": node.gap.gap_type if node.gap else None,
        "importance": node.gap.importance if node.gap else None,
        "evidence": node.gap.evidence if node.gap else [],
    }

    prompt = (
        "Write at most 2 short sentences explaining why this skill is in the "
        "learner's roadmap. Use ONLY these facts. Do not invent facts or "
        "mention courses.\n" + json.dumps(facts, ensure_ascii=False)
    )

    try:
        text = (llm_call(prompt) or "").strip()
    except Exception:
        text = ""

    return text or explain_item(node)


def phase_title(order: int, items: list[RoadmapItem]) -> str:
    label = "Foundations" if all(item.is_prerequisite for item in items) else "Core skills"
    names = ", ".join(item.skill for item in items[:3])

    if len(items) > 3:
        names += "..."

    return f"Phase {order} - {label}: {names}"


# ---------------------------------------------------------------------------
# Phases
# ---------------------------------------------------------------------------


def _split_into_groups(items: list[RoadmapItem], capacity: float) -> list[list[RoadmapItem]]:
    groups = []
    current = []
    current_hours = 0.0

    for item in items:
        current.append(item)
        current_hours += item.est_hours

        if current_hours >= capacity:
            # The phase is full (it may go slightly over): close it.
            groups.append(current)
            current = []
            current_hours = 0.0

    if current:
        groups.append(current)

    return groups


def schedule(
    items: list[RoadmapItem],
    constraints: UserConstraints,
) -> tuple[list[Phase], float, int]:
    """Return (phases, total hours, total weeks)."""

    hours_per_week = constraints.hours_per_week
    capacity = hours_per_week * constraints.weeks_per_phase

    phases = []
    cumulative = 0.0

    for order, group in enumerate(_split_into_groups(items, capacity), start=1):
        hours = round(sum(item.est_hours for item in group), 1)
        start_week = int(round(cumulative, 6) // hours_per_week) + 1
        cumulative += hours
        end_week = max(start_week, math.ceil(round(cumulative / hours_per_week, 6)))

        phases.append(
            Phase(
                order=order,
                title=phase_title(order, group),
                items=group,
                est_hours=hours,
                start_week=start_week,
                end_week=end_week,
                checkpoint="Reassess "
                + ", ".join(item.skill for item in group)
                + " - pass at the target levels to finish this phase.",
            )
        )

    total_weeks = phases[-1].end_week if phases else 0

    return phases, round(cumulative, 1), total_weeks


# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------


def normalize_known(known_skills: dict[str, str] | None, graph: nx.DiGraph) -> dict[str, str]:
    """Map skill names / concept ids to graph keys, keeping the highest level."""

    known: dict[str, str] = {}

    for name, level in (known_skills or {}).items():
        key = to_key(graph, name)

        if LEVEL_ORDER[level] > LEVEL_ORDER[known.get(key, "none")]:
            known[key] = level

    return known


def prepare_gaps(
    gaps: list[ValidatedGap],
    graph: nx.DiGraph,
) -> tuple[list[ValidatedGap], list[str]]:
    """Drop low-confidence gaps and merge two gaps on the same skill."""

    warnings = []
    best: dict[str, ValidatedGap] = {}

    for gap in gaps:
        if gap.confidence < MIN_CONFIDENCE:
            warnings.append(
                f"Skipped '{gap.skill}': confidence {gap.confidence:.2f} "
                f"is below {MIN_CONFIDENCE} (not validated)."
            )
            continue

        key = gap_key(graph, gap)
        current = best.get(key)

        if current is None:
            best[key] = gap.model_copy(deep=True)
            continue

        # Same skill twice (for example missing in the job AND weak in the
        # assessment): keep the more severe one, but keep all the evidence.
        keep, other = (gap, current) if gap.severity > current.severity else (current, gap)
        merged = keep.model_copy(deep=True)
        merged.evidence += [e for e in other.evidence if e not in merged.evidence]
        best[key] = merged

    return list(best.values()), warnings


def order_plan(nodes: dict[str, PlanNode]) -> tuple[list[PlanNode], list[str]]:
    compute_priorities(nodes)

    return order_nodes(nodes)


def attach_resources(
    ordered: list[PlanNode],
    catalog: ResourceCatalog | None = None,
) -> list[str]:
    missing = []

    for node in ordered:
        node.resources = select_resources(
            get_resources(node.key, catalog),
            node.current_level,
            node.target_level,
            MAX_RESOURCES_PER_SKILL,
        )

        if node.resources:
            node.est_hours = round(sum(r.est_hours for r in node.resources), 1)
        else:
            steps = LEVEL_ORDER[node.target_level] - LEVEL_ORDER[node.current_level]
            node.est_hours = round(max(steps, 1) * HOURS_PER_LEVEL_STEP, 1)
            missing.append(node.skill)

    if not missing:
        return []

    return [f"No learning resources found for: {', '.join(missing)}. Hours are estimates."]


def explain(ordered: list[PlanNode], llm_call: Callable[[str], str] | None = None) -> None:
    for node in ordered:
        if llm_call is None:
            node.reason = explain_item(node)
        else:
            node.reason = explain_item_with_llm(node, llm_call)


def to_items(ordered: list[PlanNode]) -> list[RoadmapItem]:
    return [
        RoadmapItem(
            skill=node.skill,
            key=node.key,
            reason=node.reason,
            is_prerequisite=node.is_prerequisite,
            importance=node.gap.importance if node.gap else None,
            current_level=node.current_level,
            target_level=node.target_level,
            priority=node.priority,
            depends_on=sorted(node.prerequisites),
            resources=node.resources,
            needs_resources=not node.resources,
            est_hours=node.est_hours,
        )
        for node in ordered
    ]


def assemble(
    items: list[RoadmapItem],
    constraints: UserConstraints,
    warnings: list[str],
    gaps: list[ValidatedGap],
    known: dict[str, str],
    cv_id: int | None = None,
    target_career: str = "",
    version: int = 1,
    completed_skills: list[str] | None = None,
) -> Roadmap:
    phases, total_hours, total_weeks = schedule(items, constraints)

    if constraints.max_weeks and total_weeks > constraints.max_weeks:
        deferrable = [
            item.skill
            for item in items
            if item.importance == "preferred" and not item.is_prerequisite
        ]

        if deferrable:
            advice = f"Consider deferring preferred skills: {', '.join(deferrable)}."
        else:
            advice = "Consider increasing weekly hours."

        warnings.append(
            f"Plan needs {total_weeks} weeks but the deadline is "
            f"{constraints.max_weeks}. {advice}"
        )

    return Roadmap(
        cv_id=cv_id,
        target_career=target_career,
        version=version,
        phases=phases,
        total_hours=total_hours,
        total_weeks=total_weeks,
        completed_skills=list(completed_skills or []),
        warnings=warnings,
        gaps_snapshot=gaps,
        known_skills_snapshot=known,
        constraints=constraints,
    )


def generate_roadmap(
    gaps: list[ValidatedGap],
    known_skills: dict[str, str] | None = None,
    cv_id: int | None = None,
    target_career: str = "",
    constraints: UserConstraints | None = None,
    version: int = 1,
    completed_skills: list[str] | None = None,
    graph: nx.DiGraph | None = None,
    catalog: ResourceCatalog | None = None,
    llm_call: Callable[[str], str] | None = None,
) -> Roadmap:
    """Full pipeline: validated gaps -> Roadmap."""

    graph = graph if graph is not None else get_graph()
    constraints = constraints or UserConstraints()

    known = normalize_known(known_skills, graph)
    clean_gaps, warnings = prepare_gaps(gaps, graph)

    nodes = build_plan_nodes(clean_gaps, known, graph)
    ordered, order_warnings = order_plan(nodes)

    warnings += order_warnings
    warnings += attach_resources(ordered, catalog)
    explain(ordered, llm_call)

    return assemble(
        items=to_items(ordered),
        constraints=constraints,
        warnings=warnings,
        gaps=clean_gaps,
        known=known,
        cv_id=cv_id,
        target_career=target_career,
        version=version,
        completed_skills=completed_skills,
    )