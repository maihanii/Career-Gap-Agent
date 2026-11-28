"""Load, validate and query the career knowledge graph."""

import json
from functools import lru_cache
from pathlib import Path

import networkx as nx

from module3.schemas import Concept, KnowledgeGraphData, Prerequisite

DATA_DIR = Path(__file__).resolve().parent / "data"
SEED_PATH = DATA_DIR / "knowledge_graph_seed.json"


def validate_graph_data(data: KnowledgeGraphData) -> None:
    """Raise ValueError if the graph data is inconsistent."""

    ids = [concept.concept_id for concept in data.concepts]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate concept_id in knowledge graph data.")

    known = set(ids)

    for edge in data.prerequisites:
        if edge.concept_id not in known:
            raise ValueError(f"Unknown concept in edge: {edge.concept_id}")
        if edge.requires_id not in known:
            raise ValueError(f"Unknown prerequisite in edge: {edge.requires_id}")
        if edge.concept_id == edge.requires_id:
            raise ValueError(f"Concept requires itself: {edge.concept_id}")

    alias_owner: dict[str, str] = {}

    for concept in data.concepts:
        for label in [concept.name, *concept.aliases]:
            key = label.casefold().strip()
            owner = alias_owner.get(key)

            if owner is not None and owner != concept.concept_id:
                raise ValueError(
                    f"Name/alias '{label}' is used by both "
                    f"{owner} and {concept.concept_id}."
                )

            alias_owner[key] = concept.concept_id

    graph = build_graph(data)

    if not nx.is_directed_acyclic_graph(graph):
        cycle = nx.find_cycle(graph)
        raise ValueError(f"Prerequisite cycle detected: {cycle}")


def build_graph(data: KnowledgeGraphData) -> nx.DiGraph:
    """Build a DiGraph where an edge A -> B means 'A requires B'."""

    graph = nx.DiGraph()

    for concept in data.concepts:
        graph.add_node(concept.concept_id, concept=concept)

    for edge in data.prerequisites:
        graph.add_edge(
            edge.concept_id,
            edge.requires_id,
            strength=edge.strength,
        )

    return graph


def load_graph_data(path: str | Path = SEED_PATH) -> KnowledgeGraphData:
    file_path = Path(path)

    if not file_path.is_file():
        raise FileNotFoundError(f"Knowledge graph data not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as file:
        raw = json.load(file)

    data = KnowledgeGraphData.model_validate(raw)
    validate_graph_data(data)

    return data


@lru_cache(maxsize=1)
def get_graph() -> nx.DiGraph:
    """Return the cached default knowledge graph."""

    return build_graph(load_graph_data())


def get_concept(graph: nx.DiGraph, concept_id: str) -> Concept | None:
    if concept_id not in graph:
        return None

    return graph.nodes[concept_id]["concept"]