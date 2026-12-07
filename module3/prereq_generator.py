"""Suggest prerequisites for ESCO concepts with an LLM, then add them to the graph.

ESCO lists the skills a job needs, not what each skill builds on. This script
asks the LLM which hand-written concepts (Python, Statistics, ...) each ESCO
concept needs. Only hand-written concepts can be prerequisites, so no new
cycles can appear: hand-written concepts never point to ESCO concepts.

Usage (from the project folder):
  python -m module3.prereq_generator generate               # writes a draft, safe to stop and rerun
  python -m module3.prereq_generator generate --redo-empty  # asks again for concepts that got none
  python -m module3.prereq_generator apply                  # adds the draft edges to the graph
"""

import json
import os
import sys
from pathlib import Path

from pydantic import BaseModel, Field

from module3.graph_store import SEED_PATH, get_graph, load_graph_data

DRAFT_PATH = Path(__file__).resolve().parent / "data" / "esco_prereq_draft.json"
ESCO_CATEGORY = "esco"
BATCH_SIZE = 10
MAX_TOKENS = 2000
MAX_PREREQS = 3
ESCO_EDGE_STRENGTH = 0.5


class ConceptPrereqs(BaseModel):
    concept_id: str
    requires: list[str] = Field(default_factory=list)


class PrereqBatch(BaseModel):
    items: list[ConceptPrereqs]


def get_prereq_llm():
    import module1.llm_setup  # noqa: F401  (loads module1/.env)
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL"),
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        temperature=0,
        timeout=60,
        max_retries=2,
        max_tokens=MAX_TOKENS,
    )


def id_lookup(graph, curated: dict[str, str]) -> dict[str, str]:
    """Any way the LLM may write a concept (id, name, alias, any case) -> its id."""

    lookup = {}
    for concept_id in curated:
        concept = graph.nodes[concept_id]["concept"]
        for label in [concept_id, concept_id.replace("_", " "), concept.name, *concept.aliases]:
            lookup[label.casefold().strip()] = concept_id
    return lookup


def curated_concepts(graph) -> dict[str, str]:
    """Hand-written concepts: concept_id -> name."""

    return {
        concept_id: attrs["concept"].name
        for concept_id, attrs in graph.nodes(data=True)
        if attrs["concept"].category != ESCO_CATEGORY
    }


def concepts_to_cover(graph) -> list[str]:
    """ESCO concepts that have questions (only those can become validated gaps)."""

    from module5.question_bank import get_bank

    with_questions = {q.concept_id for q in get_bank().questions}

    return sorted(
        concept_id
        for concept_id, attrs in graph.nodes(data=True)
        if attrs["concept"].category == ESCO_CATEGORY and concept_id in with_questions
    )


def ask_llm(graph, batch: list[str], curated: dict[str, str]) -> dict[str, list[str]]:
    from langchain_core.messages import HumanMessage, SystemMessage

    allowed = "\n".join(f"{cid}: {name}" for cid, name in curated.items())
    system_prompt = f"""
You build a learning prerequisite graph.

For each ESCO concept, choose the concepts from the ALLOWED list that a learner
must know BEFORE learning it.

RULES:
1. Use only concept_ids from the ALLOWED list, written exactly.
2. Choose at most {MAX_PREREQS}, the most direct ones only.
3. A prerequisite must really be needed first, not just related.
4. Prefer the most specific concept (Statistics, SQL, Machine Learning) over a
   general one (Programming Fundamentals) when it fits better.
5. Software, data, math, AI and IT concepts usually need at least one. Return an
   empty list when nothing in the list is truly needed first (electrical,
   mechanical, chemistry, hardware, crafts, law, media, finance, care).
   Never use Programming Fundamentals as a fallback.
6. Return one item for every concept you were given, with its concept_id unchanged.

ALLOWED:
{allowed}
"""

    lines = []
    for concept_id in batch:
        concept = graph.nodes[concept_id]["concept"]
        lines.append(f"{concept_id}: {concept.name}")

    response = get_prereq_llm().with_structured_output(PrereqBatch).invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content="ESCO concepts:\n" + "\n".join(lines)),
    ])

    lookup = id_lookup(graph, curated)
    result = {}
    for item in response.items:
        if item.concept_id not in batch:
            continue
        ids = [lookup.get(r.casefold().strip()) for r in item.requires]
        clean = [r for r in dict.fromkeys(ids) if r]
        result[item.concept_id] = clean[:MAX_PREREQS]

    return result


def load_draft() -> dict[str, list[str]]:
    if not DRAFT_PATH.is_file():
        return {}
    return json.loads(DRAFT_PATH.read_text(encoding="utf-8"))


def save_draft(draft: dict[str, list[str]]) -> None:
    temp_path = DRAFT_PATH.with_suffix(".tmp")
    temp_path.write_text(json.dumps(draft, indent=2, ensure_ascii=False), encoding="utf-8")
    temp_path.replace(DRAFT_PATH)


def generate(redo_empty: bool = False) -> None:
    graph = get_graph()
    curated = curated_concepts(graph)
    draft = load_draft()
    todo = [
        cid for cid in concepts_to_cover(graph)
        if cid not in draft or (redo_empty and draft[cid] == [])
    ]

    print(f"{len(draft)} done, {len(todo)} to go.")

    try:
        for start in range(0, len(todo), BATCH_SIZE):
            batch = todo[start:start + BATCH_SIZE]

            try:
                answers = ask_llm(graph, batch, curated)
            except Exception as error:
                print(f"  batch failed: {error}")
                if "402" in str(error):
                    print("No credits left (402). Stopping; run again later to continue.")
                    break
                continue

            draft.update(answers)
            save_draft(draft)
            print(f"{len(draft)} concepts done")
    except KeyboardInterrupt:
        print("\nStopped. The draft is saved; run again to continue.")

    with_edges = sum(1 for reqs in draft.values() if reqs)
    print(f"\nDraft: {len(draft)} concepts, {with_edges} with prerequisites: {DRAFT_PATH}")


def apply() -> None:
    graph = get_graph()
    curated = curated_concepts(graph)
    draft = load_draft()
    data = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    existing = {(e["concept_id"], e["requires_id"]) for e in data["prerequisites"]}
    added = 0

    for concept_id, requires in draft.items():
        if concept_id not in graph or graph.nodes[concept_id]["concept"].category != ESCO_CATEGORY:
            continue
        for requires_id in requires or []:
            if requires_id in curated and (concept_id, requires_id) not in existing:
                data["prerequisites"].append(
                    {"concept_id": concept_id, "requires_id": requires_id, "strength": ESCO_EDGE_STRENGTH}
                )
                existing.add((concept_id, requires_id))
                added += 1

    temp_path = SEED_PATH.with_suffix(".tmp")
    temp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    load_graph_data(temp_path)  # raises if the graph is invalid (cycle, unknown id)
    temp_path.replace(SEED_PATH)

    print(f"Added {added} edges. The graph now has {len(data['prerequisites'])} prerequisites.")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""

    if command == "generate":
        generate(redo_empty="--redo-empty" in sys.argv)
    elif command == "apply":
        apply()
    else:
        print(__doc__)