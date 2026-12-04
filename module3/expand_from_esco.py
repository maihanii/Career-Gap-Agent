"""Make every ESCO career usable for gap analysis and roadmaps.

A career is supported when at least 3 of its requirements are knowledge-graph
concepts. This script adds the fewest ESCO requirements as new concepts so that
every career in module2/data/esco_career_dataset.json reaches 3, and maps each
added ESCO phrase to its concept.

    python -m module3.expand_from_esco            # check only, writes nothing
    python -m module3.expand_from_esco --apply    # writes the graph and the ESCO map
    python -m module3.expand_from_esco --all --apply   # adds EVERY ESCO requirement

--apply keeps a copy of both files (*.before_esco.json). Restart the API after it.

The new concepts come straight from ESCO, so they have no prerequisite links,
no assessment questions and no learning resources yet: they appear in gap
analysis and roadmaps, but the assessment cannot test them.
"""

import argparse
import collections
import json
import re
import shutil
import sys
from pathlib import Path

from module2.requirement_filter import is_academic_research_requirement
from module3.concept_resolver import resolve_concept
from module3.graph_store import SEED_PATH, build_graph, validate_graph_data
from module3.schemas import Concept, KnowledgeGraphData

ROOT = Path(__file__).resolve().parents[1]
CAREERS_PATH = ROOT / "module2" / "data" / "esco_career_dataset.json"
ESCO_MAP_PATH = ROOT / "module2" / "data" / "esco_concept_map.json"
MIN_CONCEPTS = 3  # same rule as module2/career_discovery_agent.py
CATEGORY = "esco"


def read_json(path: Path):
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def write_json(path: Path, data) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
        file.write("\n")


def load_careers() -> list[tuple[str, list[str], set[str]]]:
    """(title, requirement phrases, knowledge phrases) per unique career."""

    careers, seen = [], set()

    for career in read_json(CAREERS_PATH):
        if career["career_id"] in seen:
            continue
        seen.add(career["career_id"])

        phrases = [s if isinstance(s, str) else s["name"] for s in career["required_skills"]]
        phrases += list(career["required_knowledge"])
        phrases = [
            p.strip() for p in phrases
            if isinstance(p, str) and p.strip() and not is_academic_research_requirement(p)
        ]
        knowledge = {k.strip().casefold() for k in career["required_knowledge"]}
        careers.append((career["title"], list(dict.fromkeys(phrases)), knowledge))

    return careers


def concept_of(phrase: str, esco_map: dict, graph) -> str | None:
    """The concept a phrase already maps to (same order as module4/career_adapter.py)."""

    concept_id = esco_map.get(phrase.casefold())
    if concept_id and concept_id in graph:
        return concept_id

    return resolve_concept(graph, phrase).concept_id


def make_id(phrase: str, taken: set[str]) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", phrase.casefold()).strip("_")[:60] or "concept"
    base = f"esco_{base}"
    concept_id, number = base, 2

    while concept_id in taken:
        concept_id = f"{base}_{number}"
        number += 1

    taken.add(concept_id)
    return concept_id


def expand(graph_data: dict, esco_map_file: dict, add_all: bool = False) -> tuple[dict, dict, dict]:
    current = KnowledgeGraphData.model_validate(graph_data)
    graph = build_graph(current)
    esco_map = dict(esco_map_file["map"])
    careers = load_careers()

    def covered(phrases):
        return {c for c in (concept_of(p, esco_map, graph) for p in phrases) if c}

    before = [title for title, phrases, _ in careers if len(covered(phrases)) >= MIN_CONCEPTS]

    # Phrases of careers that already work (the Data & AI demo) are used last,
    # so adding concepts for other careers changes those careers as little as possible.
    protected = {
        p.casefold()
        for title, phrases, _ in careers
        if title in before
        for p in phrases
    }
    frequency = collections.Counter(p.casefold() for _, phrases, _ in careers for p in phrases)

    taken_ids = set(graph.nodes)
    taken_labels = {
        label.casefold()
        for concept in current.concepts
        for label in [concept.name, *concept.aliases]
    }
    new_concepts: dict[str, Concept] = {}  # phrase (casefold) -> concept
    new_map: dict[str, str] = {}

    for title, phrases, knowledge in careers:
        have = covered(phrases) | {
            new_concepts[p.casefold()].concept_id for p in phrases if p.casefold() in new_concepts
        }

        candidates = sorted(
            (p for p in phrases if not concept_of(p, esco_map, graph) and p.casefold() not in new_concepts),
            key=lambda p: (p.casefold() in protected, p.casefold() not in knowledge, -frequency[p.casefold()]),
        )

        for phrase in candidates:
            if not add_all and len(have) >= MIN_CONCEPTS:
                break

            key = phrase.casefold()
            if key in taken_labels:
                continue  # the name is already a label of another concept

            concept = Concept(
                concept_id=make_id(phrase, taken_ids),
                name=phrase[0].upper() + phrase[1:],
                description=f"ESCO requirement: {phrase}.",
                category=CATEGORY,
                level=2,
                aliases=[],
            )
            new_concepts[key] = concept
            new_map[key] = concept.concept_id
            taken_labels.add(key)
            have.add(concept.concept_id)

    merged = KnowledgeGraphData(
        concepts=[*current.concepts, *new_concepts.values()],
        prerequisites=current.prerequisites,
    )
    validate_graph_data(merged)

    merged_map = {**esco_map_file, "map": {**esco_map, **new_map}}
    merged_graph = build_graph(merged)
    after = [
        title for title, phrases, _ in careers
        if len({c for c in (concept_of(p, merged_map["map"], merged_graph) for p in phrases) if c}) >= MIN_CONCEPTS
    ]

    report = {
        "careers": len(careers),
        "before": len(before),
        "after": len(after),
        "new_concepts": len(new_concepts),
        "not_covered": [t for t, _, _ in careers if t not in set(after)],
    }

    return merged.model_dump(mode="json"), merged_map, report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="write the new graph and ESCO map")
    parser.add_argument("--all", action="store_true", help="add every ESCO requirement, not only 3 per career")
    args = parser.parse_args(argv)

    graph_data = read_json(SEED_PATH)

    if not args.all and any(c.get("category") == CATEGORY for c in graph_data["concepts"]):
        print("ESCO concepts were already added. Restore the *.before_esco.json copies to run it again.")
        return 1

    merged_graph, merged_map, report = expand(graph_data, read_json(ESCO_MAP_PATH), add_all=args.all)

    print(f"ESCO careers: {report['careers']}")
    print(f"Supported (gap analysis + roadmap): {report['before']} -> {report['after']}")
    print(f"Graph: {len(graph_data['concepts'])} -> {len(merged_graph['concepts'])} concepts "
          f"({report['new_concepts']} new from ESCO)")
    if report["not_covered"]:
        print(f"Still not covered ({len(report['not_covered'])}): {', '.join(report['not_covered'][:10])}")

    if not args.apply:
        print("\nCheck only: nothing was written. Run again with --apply.")
        return 0

    for path in (SEED_PATH, ESCO_MAP_PATH):
        backup = path.with_name(path.stem + ".before_esco.json")
        if not backup.exists():
            shutil.copyfile(path, backup)

    write_json(SEED_PATH, merged_graph)
    write_json(ESCO_MAP_PATH, merged_map)

    print("\nDone. Restart the API (Ctrl+C, then python -m uvicorn app.main:app).")
    return 0


if __name__ == "__main__":
    sys.exit(main())