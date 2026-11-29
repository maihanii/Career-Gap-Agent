"""Roadmap Agent: orchestrates the steps. Each step is a method so the
LangGraph workflow (workflow.py) can call them one by one as nodes."""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple, Union

from . import config
from .adapters import normalize_known_skills, to_validated_gaps
from .dependency import build_plan_nodes, compute_priorities, order_nodes
from .explainer import Explainer, TemplateExplainer
from .graph_provider import KnowledgeGraphProvider
from .planner import schedule
from .resource_provider import ResourceProvider, select_resources
from .schemas import (LEVEL_ORDER, PlanNode, Roadmap, RoadmapItem,
                      UserConstraints, ValidatedGap)
from .utils import normalize_skill


class RoadmapAgent:
    def __init__(self, graph: KnowledgeGraphProvider, resources: ResourceProvider,
                 explainer: Optional[Explainer] = None):
        self.graph = graph
        self.resources = resources
        self.explainer = explainer or TemplateExplainer()

    # ---- step 1: keep only validated, de-duplicated gaps -------------------
    def prepare_gaps(self, gaps: Iterable[Union[ValidatedGap, dict]]) -> Tuple[List[ValidatedGap], List[str]]:
        warnings: List[str] = []
        best: Dict[str, ValidatedGap] = {}
        for gap in to_validated_gaps(gaps):
            if gap.confidence < config.MIN_CONFIDENCE:
                warnings.append(f"Skipped '{gap.skill}': confidence {gap.confidence:.2f} "
                                f"is below {config.MIN_CONFIDENCE} (not validated).")
                continue
            key = normalize_skill(gap.skill)
            if key not in best or gap.severity > best[key].severity:
                best[key] = gap
        return list(best.values()), warnings

    # ---- step 2: nodes + prerequisites -------------------------------------
    def build_nodes(self, gaps: List[ValidatedGap], known_skills: Dict[str, str]) -> Dict[str, PlanNode]:
        return build_plan_nodes(gaps, known_skills, self.graph)

    # ---- step 3: priority + topological order ------------------------------
    def order(self, nodes: Dict[str, PlanNode]) -> Tuple[List[PlanNode], List[str]]:
        compute_priorities(nodes)
        return order_nodes(nodes)

    # ---- step 4: resources from the RAG ------------------------------------
    def attach_resources(self, ordered: List[PlanNode]) -> List[str]:
        warnings: List[str] = []
        for node in ordered:
            candidates = self.resources.get_resources(node.skill, node.target_level, config.RAG_TOP_K)
            node.resources = select_resources(candidates, node.current_level, node.target_level,
                                              config.MAX_RESOURCES_PER_SKILL)
            if node.resources:
                node.est_hours = round(sum(r.est_hours for r in node.resources), 1)
            else:
                steps = LEVEL_ORDER[node.target_level] - LEVEL_ORDER[node.current_level]
                node.est_hours = round(max(steps, 1) * config.HOURS_PER_LEVEL_STEP, 1)
                warnings.append(f"No learning resources found for '{node.skill}'; "
                                f"hours are an estimate.")
        return warnings

    # ---- step 5: reasons ---------------------------------------------------
    def explain(self, ordered: List[PlanNode]) -> None:
        for node in ordered:
            node.reason = self.explainer.explain_item(node)

    # ---- step 6: items -> phases -> Roadmap --------------------------------
    def to_items(self, ordered: List[PlanNode], nodes: Dict[str, PlanNode]) -> List[RoadmapItem]:
        return [RoadmapItem(
            skill=n.skill,
            reason=n.reason,
            is_prerequisite=n.is_prerequisite,
            importance=n.gap.importance if n.gap else None,
            current_level=n.current_level,
            target_level=n.target_level,
            priority=n.priority,
            depends_on=[nodes[p].skill for p in sorted(n.prerequisites)],
            resources=n.resources,
            needs_resources=not n.resources,
            est_hours=n.est_hours,
        ) for n in ordered]

    def assemble(self, user_id: str, target_career: str, items: List[RoadmapItem],
                 constraints: UserConstraints, version: int, warnings: List[str],
                 gaps: List[ValidatedGap], known: Dict[str, str],
                 completed: Optional[List[str]] = None) -> Roadmap:
        phases, total_hours, total_weeks = schedule(items, constraints, self.explainer.phase_title)
        if constraints.max_weeks and total_weeks > constraints.max_weeks:
            deferrable = [i.skill for i in items if i.importance == "preferred" and not i.is_prerequisite]
            warnings.append(
                f"Plan needs {total_weeks} weeks but the deadline is {constraints.max_weeks}. "
                + (f"Consider deferring preferred skills: {', '.join(deferrable)}."
                   if deferrable else "Consider increasing weekly hours."))
        return Roadmap(user_id=user_id, target_career=target_career, version=version,
                       phases=phases, total_hours=total_hours, total_weeks=total_weeks,
                       completed_skills=list(completed or []), warnings=warnings,
                       gaps_snapshot=gaps, known_skills_snapshot=known, constraints=constraints)

    # ---- full pipeline -----------------------------------------------------
    def generate(self, user_id: str, target_career: str,
                 gaps: Iterable[Union[ValidatedGap, dict]],
                 known_skills: Optional[Dict[str, str]] = None,
                 constraints: Optional[UserConstraints] = None,
                 version: int = 1, completed_skills: Optional[List[str]] = None) -> Roadmap:
        constraints = constraints or UserConstraints()
        known = normalize_known_skills(known_skills)
        clean_gaps, warnings = self.prepare_gaps(gaps)
        nodes = self.build_nodes(clean_gaps, known)
        ordered, order_warnings = self.order(nodes)
        warnings += order_warnings
        warnings += self.attach_resources(ordered)
        self.explain(ordered)
        items = self.to_items(ordered, nodes)
        return self.assemble(user_id, target_career, items, constraints, version,
                             warnings, clean_gaps, known, completed_skills)
