"""Build the roadmap's skill list from the knowledge graph (module3).

In short:
- one node per validated gap,
- every prerequisite the user does not know yet is added too,
  following the graph edges (A -> B means "A requires B"),
- if the user already knows a prerequisite, it is skipped together with
  everything under it (same idea as module5's adaptive assessment),
- each node gets a priority, then nodes are ordered so prerequisites
  always come first.
"""

import heapq
from collections import defaultdict, deque

import networkx as nx

from module3.concept_resolver import skill_key
from module3.graph_store import get_concept
from module6.schemas import LEVEL_ORDER, PlanNode, ValidatedGap

PREREQ_TARGET_LEVEL = "beginner"  # level we aim for in auto-added prerequisites

# Priority weights (sum to 1.0)
W_SEVERITY = 0.40  # how bad the gap is
W_IMPORTANCE = 0.25  # required vs preferred in the job
W_CONFIDENCE = 0.10  # how sure we are about the gap
W_FANOUT = 0.25  # how many other skills in the plan depend on it

IMPORTANCE_SCORE = {"required": 1.0, "preferred": 0.5}


def to_key(graph: nx.DiGraph, name: str) -> str:
    """Comparison key for a skill: its concept id, or its normalized name."""

    if name in graph:
        return name

    return skill_key(graph, name)[0]


def gap_key(graph: nx.DiGraph, gap: ValidatedGap) -> str:
    if gap.concept_id and gap.concept_id in graph:
        return gap.concept_id

    return to_key(graph, gap.skill)


def _level_index(known: dict[str, str], key: str) -> int:
    return LEVEL_ORDER[known.get(key, "none")]


def build_plan_nodes(
    gaps: list[ValidatedGap],
    known: dict[str, str],
    graph: nx.DiGraph,
) -> dict[str, PlanNode]:
    """One node per gap, plus every missing prerequisite (transitively).

    `known` maps skill keys (see to_key) to the level the user already has.
    """

    nodes: dict[str, PlanNode] = {}

    for gap in gaps:
        key = gap_key(graph, gap)

        if _level_index(known, key) >= LEVEL_ORDER[gap.target_level]:
            continue  # already reached the target (for example after a reassessment)

        start = gap.current_level

        if _level_index(known, key) > LEVEL_ORDER[start]:
            start = known[key]

        nodes[key] = PlanNode(
            skill=gap.skill,
            key=key,
            current_level=start,
            target_level=gap.target_level,
            is_prerequisite=False,
            gap=gap,
        )

    queue = deque(nodes)
    visited: set[str] = set()

    while queue:
        key = queue.popleft()

        if key in visited or key not in graph:
            continue

        visited.add(key)
        node = nodes[key]

        for prereq_id in sorted(graph.successors(key)):
            if prereq_id not in nodes:
                if _level_index(known, prereq_id) >= LEVEL_ORDER[PREREQ_TARGET_LEVEL]:
                    continue  # the user already knows this prerequisite

                concept = get_concept(graph, prereq_id)

                nodes[prereq_id] = PlanNode(
                    skill=concept.name if concept else prereq_id,
                    key=prereq_id,
                    current_level=known.get(prereq_id, "none"),
                    target_level=PREREQ_TARGET_LEVEL,
                    is_prerequisite=True,
                )

            node.prerequisites.add(prereq_id)

            if node.skill not in nodes[prereq_id].required_by:
                nodes[prereq_id].required_by.append(node.skill)

            queue.append(prereq_id)

    return nodes


def _dependents_map(nodes: dict[str, PlanNode]) -> dict[str, list[str]]:
    dependents = defaultdict(list)

    for key, node in nodes.items():
        for prereq in node.prerequisites:
            dependents[prereq].append(key)

    return dependents


def compute_priorities(nodes: dict[str, PlanNode]) -> None:
    """Fill node.priority (0..1). Prerequisites inherit urgency from what needs them."""

    dependents = _dependents_map(nodes)

    def reach(start: str) -> set[str]:
        seen: set[str] = set()
        stack = [start]

        while stack:
            current = stack.pop()

            for dependent in dependents[current]:
                if dependent not in seen and dependent != start:
                    seen.add(dependent)
                    stack.append(dependent)

        return seen

    reached = {key: reach(key) for key in nodes}
    max_fanout = max((len(v) for v in reached.values()), default=0) or 1

    for key, node in nodes.items():
        if node.gap:
            severity = node.gap.severity
            importance = IMPORTANCE_SCORE[node.gap.importance]
            confidence = node.gap.confidence
        else:
            # A prerequisite is as urgent as the most urgent gap that needs it.
            needed_by = [nodes[d].gap for d in reached[key] if nodes[d].gap]
            severity = max((g.severity for g in needed_by), default=0.5)
            importance = max((IMPORTANCE_SCORE[g.importance] for g in needed_by), default=0.5)
            confidence = 1.0

        node.priority = round(
            W_SEVERITY * severity
            + W_IMPORTANCE * importance
            + W_CONFIDENCE * confidence
            + W_FANOUT * (len(reached[key]) / max_fanout),
            4,
        )


def order_nodes(nodes: dict[str, PlanNode]) -> tuple[list[PlanNode], list[str]]:
    """Prerequisites first; among the ready ones, highest priority first."""

    indegree = {key: len(node.prerequisites) for key, node in nodes.items()}
    dependents = _dependents_map(nodes)

    heap = [(-node.priority, key) for key, node in nodes.items() if indegree[key] == 0]
    heapq.heapify(heap)

    ordered: list[PlanNode] = []

    while heap:
        _, key = heapq.heappop(heap)
        ordered.append(nodes[key])

        for dependent in dependents[key]:
            indegree[dependent] -= 1

            if indegree[dependent] == 0:
                heapq.heappush(heap, (-nodes[dependent].priority, dependent))

    warnings: list[str] = []

    if len(ordered) < len(nodes):
        # Only possible if the graph has a cycle (module3 normally refuses those).
        placed = {node.key for node in ordered}
        rest = sorted(
            (node for key, node in nodes.items() if key not in placed),
            key=lambda node: (-node.priority, node.key),
        )
        warnings.append(
            "Circular prerequisites detected between: "
            + ", ".join(node.skill for node in rest)
            + ". Ordered by priority instead; please check the knowledge graph."
        )
        ordered.extend(rest)

    return ordered, warnings