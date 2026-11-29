"""LangGraph wrapper (optional). Same steps as RoadmapAgent.generate(), as graph nodes.

    prepare_gaps -> build_nodes -> order -> attach_resources -> explain -> assemble

Needs `pip install langgraph`. Plug the compiled graph into the main
Multi-Agent graph as the roadmap node (Milestone 11).
"""
from __future__ import annotations

from typing import Any, Dict, List, TypedDict

from .adapters import normalize_known_skills
from .roadmap_agent import RoadmapAgent
from .schemas import UserConstraints


class RoadmapState(TypedDict, total=False):
    # inputs
    user_id: str
    target_career: str
    gaps: List[Any]
    known_skills: Dict[str, str]
    constraints: UserConstraints
    version: int
    # working state
    clean_gaps: List[Any]
    nodes: Dict[str, Any]
    ordered: List[Any]
    warnings: List[str]
    # output
    roadmap: Any


def build_roadmap_graph(agent: RoadmapAgent):
    from langgraph.graph import END, START, StateGraph

    def prepare_gaps(state: RoadmapState) -> RoadmapState:
        clean, warns = agent.prepare_gaps(state["gaps"])
        return {"clean_gaps": clean, "warnings": warns,
                "known_skills": normalize_known_skills(state.get("known_skills"))}

    def build_nodes(state: RoadmapState) -> RoadmapState:
        return {"nodes": agent.build_nodes(state["clean_gaps"], state["known_skills"])}

    def order(state: RoadmapState) -> RoadmapState:
        ordered, warns = agent.order(state["nodes"])
        return {"ordered": ordered, "warnings": state["warnings"] + warns}

    def attach_resources(state: RoadmapState) -> RoadmapState:
        warns = agent.attach_resources(state["ordered"])
        return {"warnings": state["warnings"] + warns}

    def explain(state: RoadmapState) -> RoadmapState:
        agent.explain(state["ordered"])
        return {}

    def assemble(state: RoadmapState) -> RoadmapState:
        constraints = state.get("constraints") or UserConstraints()
        items = agent.to_items(state["ordered"], state["nodes"])
        roadmap = agent.assemble(state["user_id"], state["target_career"], items, constraints,
                                 state.get("version", 1), list(state["warnings"]),
                                 state["clean_gaps"], state["known_skills"])
        return {"roadmap": roadmap}

    graph = StateGraph(RoadmapState)
    steps = [("prepare_gaps", prepare_gaps), ("build_nodes", build_nodes), ("order", order),
             ("attach_resources", attach_resources), ("explain", explain), ("assemble", assemble)]
    for name, fn in steps:
        graph.add_node(name, fn)
    graph.add_edge(START, steps[0][0])
    for (a, _), (b, _) in zip(steps, steps[1:]):
        graph.add_edge(a, b)
    graph.add_edge(steps[-1][0], END)
    return graph.compile()
