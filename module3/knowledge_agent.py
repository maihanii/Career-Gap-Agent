"""Knowledge Agent: prerequisite reasoning over the knowledge graph.

The graph only produces hypotheses. A prerequisite becomes a validated
knowledge gap only after assessment evidence (handled by later modules).
"""

import networkx as nx

from module3.schemas import RootCauseCandidate


def _require_concept(graph: nx.DiGraph, concept_id: str) -> None:
    if concept_id not in graph:
        raise ValueError(f"Unknown concept: {concept_id}")


def _name(graph: nx.DiGraph, concept_id: str) -> str:
    return graph.nodes[concept_id]["concept"].name


def get_direct_prerequisites(graph: nx.DiGraph, concept_id: str) -> list[str]:
    _require_concept(graph, concept_id)
    return sorted(graph.successors(concept_id))


def get_all_prerequisites(graph: nx.DiGraph, concept_id: str) -> list[str]:
    _require_concept(graph, concept_id)
    return sorted(nx.descendants(graph, concept_id))


def get_dependents(graph: nx.DiGraph, concept_id: str) -> list[str]:
    """Concepts that (directly or indirectly) require this concept."""

    _require_concept(graph, concept_id)
    return sorted(nx.ancestors(graph, concept_id))


def get_root_cause_candidates(
    graph: nx.DiGraph,
    concept_id: str,
    max_depth: int | None = None,
) -> list[RootCauseCandidate]:
    """List prerequisites that could explain a gap in `concept_id`.

    Ordered nearest-first (depth 1 = direct prerequisite). Each candidate
    carries the shortest path from the concept, so the explanation can show
    the chain, for example A/B Testing -> Hypothesis Testing -> Statistics.
    """

    _require_concept(graph, concept_id)

    if max_depth is not None and (
        not isinstance(max_depth, int) or isinstance(max_depth, bool) or max_depth < 1
    ):
        raise ValueError("max_depth must be a positive integer.")

    paths = nx.single_source_shortest_path(graph, concept_id)
    candidates = []

    for target, path in paths.items():
        depth = len(path) - 1

        if depth < 1:
            continue

        if max_depth is not None and depth > max_depth:
            continue

        candidates.append(
            RootCauseCandidate(
                source_concept_id=concept_id,
                concept_id=target,
                concept_name=_name(graph, target),
                depth=depth,
                path=path,
                path_names=[_name(graph, node) for node in path],
            )
        )

    candidates.sort(key=lambda item: (item.depth, item.concept_name))

    return candidates


def get_learning_order(graph: nx.DiGraph, target_ids: list[str]) -> list[str]:
    """Order the targets and all their prerequisites, prerequisites first."""

    wanted: set[str] = set()

    for concept_id in target_ids:
        _require_concept(graph, concept_id)
        wanted.add(concept_id)
        wanted.update(nx.descendants(graph, concept_id))

    subgraph = graph.subgraph(wanted)

    # Edges point from a concept to its prerequisite, so reverse the order.
    order = list(nx.lexicographical_topological_sort(subgraph))
    order.reverse()

    return order


def filter_unmet(
    graph: nx.DiGraph,
    order: list[str],
    known_ids: set[str],
) -> list[str]:
    """Drop concepts the user already knows, keeping the learning order."""

    return [concept_id for concept_id in order if concept_id not in known_ids]