"""Core graph logic: build nodes, add prerequisites, prioritize, order."""
from __future__ import annotations

import heapq
from collections import defaultdict, deque
from typing import Dict, List, Tuple

from .config import (IMPORTANCE_SCORE, PREREQ_TARGET_LEVEL, W_CONFIDENCE,
                     W_FANOUT, W_IMPORTANCE, W_SEVERITY)
from .graph_provider import KnowledgeGraphProvider
from .schemas import LEVEL_ORDER, PlanNode, ValidatedGap
from .utils import normalize_skill


def build_plan_nodes(gaps: List[ValidatedGap], known_skills: Dict[str, str],
                     graph: KnowledgeGraphProvider) -> Dict[str, PlanNode]:
    """One node per gap, plus every missing prerequisite (transitively)."""
    known = {normalize_skill(s): lvl for s, lvl in known_skills.items()}
    nodes: Dict[str, PlanNode] = {}

    for gap in gaps:
        key = normalize_skill(gap.skill)
        if LEVEL_ORDER[known.get(key, "none")] >= LEVEL_ORDER[gap.target_level]:
            continue  # user already reached the target (e.g. after reassessment)
        start = gap.current_level
        if LEVEL_ORDER[known.get(key, "none")] > LEVEL_ORDER[start]:
            start = known[key]
        nodes[key] = PlanNode(skill=gap.skill, key=key, current_level=start,
                              target_level=gap.target_level, is_prerequisite=False, gap=gap)

    queue, visited = deque(list(nodes)), set()
    while queue:
        key = queue.popleft()
        if key in visited:
            continue
        visited.add(key)
        node = nodes[key]
        for edge in graph.get_prerequisites(node.skill):
            pkey = normalize_skill(edge.prerequisite)
            if pkey == key:
                continue
            if pkey not in nodes:
                if LEVEL_ORDER[known.get(pkey, "none")] >= LEVEL_ORDER[PREREQ_TARGET_LEVEL]:
                    continue  # user already knows this prerequisite
                nodes[pkey] = PlanNode(skill=edge.prerequisite, key=pkey,
                                       current_level=known.get(pkey, "none"),
                                       target_level=PREREQ_TARGET_LEVEL, is_prerequisite=True)
            node.prerequisites.add(pkey)
            if node.skill not in nodes[pkey].required_by:
                nodes[pkey].required_by.append(node.skill)
            queue.append(pkey)
    return nodes


def compute_priorities(nodes: Dict[str, PlanNode]) -> None:
    """Fill `node.priority` (0..1). Prerequisites inherit urgency from what needs them."""
    dependents = defaultdict(set)
    for key, node in nodes.items():
        for p in node.prerequisites:
            dependents[p].add(key)

    def reach(start: str) -> set:
        seen, stack = set(), [start]
        while stack:
            cur = stack.pop()
            for d in dependents[cur]:
                if d not in seen and d != start:
                    seen.add(d)
                    stack.append(d)
        return seen

    reached = {k: reach(k) for k in nodes}
    max_fanout = max((len(v) for v in reached.values()), default=0) or 1

    def gap_scores(n: PlanNode) -> Tuple[float, float, float]:
        g = n.gap
        return g.severity, IMPORTANCE_SCORE[g.importance], g.confidence

    for key, node in nodes.items():
        if node.gap:
            sev, imp, conf = gap_scores(node)
        else:  # prerequisite: be as urgent as the most urgent skill that needs it
            deps = [nodes[d] for d in reached[key] if nodes[d].gap]
            sev = max((d.gap.severity for d in deps), default=0.5)
            imp = max((IMPORTANCE_SCORE[d.gap.importance] for d in deps), default=0.5)
            conf = 1.0
        node.priority = round(W_SEVERITY * sev + W_IMPORTANCE * imp + W_CONFIDENCE * conf
                              + W_FANOUT * (len(reached[key]) / max_fanout), 4)


def order_nodes(nodes: Dict[str, PlanNode]) -> Tuple[List[PlanNode], List[str]]:
    """Topological order (prerequisites first); highest priority first among equals."""
    indegree = {k: len(n.prerequisites) for k, n in nodes.items()}
    dependents = defaultdict(list)
    for key, node in nodes.items():
        for p in node.prerequisites:
            dependents[p].append(key)

    heap = [(-n.priority, k) for k, n in nodes.items() if indegree[k] == 0]
    heapq.heapify(heap)
    ordered: List[PlanNode] = []
    while heap:
        _, key = heapq.heappop(heap)
        ordered.append(nodes[key])
        for d in dependents[key]:
            indegree[d] -= 1
            if indegree[d] == 0:
                heapq.heappush(heap, (-nodes[d].priority, d))

    warnings: List[str] = []
    if len(ordered) < len(nodes):  # cycle in the Knowledge Graph
        placed = {n.key for n in ordered}
        rest = sorted((n for k, n in nodes.items() if k not in placed),
                      key=lambda n: (-n.priority, n.key))
        warnings.append("Circular prerequisites detected between: "
                        + ", ".join(n.skill for n in rest)
                        + ". Ordered by priority instead; please check the Knowledge Graph.")
        ordered.extend(rest)
    return ordered, warnings
