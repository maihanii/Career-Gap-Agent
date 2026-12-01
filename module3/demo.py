"""Small demo: ask the knowledge graph what could explain a skill gap."""

import sys

from module3.graph_store import get_graph
from module3.concept_resolver import resolve_concept
from module3.knowledge_agent import get_root_cause_candidates


def main():
    skill = sys.argv[1] if len(sys.argv) > 1 else "split testing"

    graph = get_graph()
    match = resolve_concept(graph, skill, use_semantic=True)

    print(f"\nSkill you typed: {skill}")

    if match.concept_id is None:
        print("This skill is not in the knowledge graph yet.")
        return

    print(f"Understood as:   {match.concept_name}  (matched by {match.method})")
    print("\nPossible root causes (nearest first):\n")

    candidates = get_root_cause_candidates(graph, match.concept_id)

    if not candidates:
        print("No prerequisites: this is a foundational skill.")
        return

    for item in candidates:
        chain = " -> ".join(item.path_names)
        print(f"  level {item.depth}: {item.concept_name}")
        print(f"           path: {chain}\n")


if __name__ == "__main__":
    main()