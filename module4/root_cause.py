"""Ask the knowledge graph for possible root causes of skill gaps.

Two kinds of hypotheses are built:
- missing: the job asks for a skill the CV does not show.
- hidden: the CV shows the skill, but some of its prerequisites do not
  appear anywhere in the CV. The user may not know these gaps exist.

All hypotheses start as "suspected" until assessment evidence exists.
"""

import networkx as nx

from module3.concept_resolver import skill_key
from module3.graph_store import get_graph
from module3.knowledge_agent import get_root_cause_candidates
from module4.schemas import (
    EvidenceLevel,
    GapKind,
    GapStatus,
    HypothesisCandidate,
    RootCauseHypothesis,
    SkillEvidence,
    SkillGap,
)

def _candidates(
    graph: nx.DiGraph,
    concept_id: str,
    known_keys: set[str],
    max_depth: int | None,
) -> list[HypothesisCandidate]:
    """Prerequisites of a concept, not-in-CV first, then nearest first."""

    items = [
        HypothesisCandidate(
            concept_id=raw.concept_id,
            concept_name=raw.concept_name,
            depth=raw.depth,
            path_names=raw.path_names,
            in_cv=raw.concept_id in known_keys,
        )
        for raw in get_root_cause_candidates(graph, concept_id, max_depth=max_depth)
    ]

    items.sort(key=lambda c: (c.in_cv, c.depth, c.concept_name))

    return items

def build_root_cause_hypotheses(
    gaps: list[SkillGap],
    graph: nx.DiGraph | None = None,
    max_depth: int | None = None,
    known_keys: set[str] | None = None,
) -> list[RootCauseHypothesis]:
    """One 'missing' hypothesis per gap that exists in the knowledge graph.

    Candidates the CV already mentions are kept but marked in_cv=True,
    because a claimed skill can still be weak.
    """

    graph = graph or get_graph()
    known_keys = known_keys or set()
    hypotheses = []

    for gap in gaps:
        if not gap.concept_id:
            continue

        candidates = _candidates(graph, gap.concept_id, known_keys, max_depth)

        if not candidates:
            continue

        hypotheses.append(
            RootCauseHypothesis(
                gap_skill=gap.skill,
                concept_id=gap.concept_id,
                gap_kind=GapKind.MISSING,
                status=GapStatus.SUSPECTED,
                candidates=candidates,
            )
        )

    return hypotheses

def build_hidden_gap_hypotheses(
    matched_skills: list[str],
    evidence: dict[str, SkillEvidence],
    graph: nx.DiGraph | None = None,
    max_depth: int | None = None,
) -> list[RootCauseHypothesis]:
    """Hidden gaps: prerequisites of matched skills that the CV never shows.

    A hypothesis is created only when at least one prerequisite is absent
    from the CV, so a well-supported skill produces nothing.
    """

    graph = graph or get_graph()
    known_keys = set(evidence)
    hypotheses = []

    for skill in matched_skills:
        key, concept_id = skill_key(graph, skill)

        if not concept_id:
            continue

        candidates = _candidates(graph, concept_id, known_keys, max_depth)
        unseen = [c for c in candidates if not c.in_cv]

        if not unseen:
            continue

        item = evidence.get(key)

        hypotheses.append(
            RootCauseHypothesis(
                gap_skill=skill,
                concept_id=concept_id,
                gap_kind=GapKind.HIDDEN,
                skill_evidence=item.level if item else None,
                status=GapStatus.SUSPECTED,
                candidates=unseen,
            )
        )

    return hypotheses


def find_skills_to_verify(
    matched_skills: list[str],
    evidence: dict[str, SkillEvidence],
    graph: nx.DiGraph | None = None,
) -> list[str]:
    """Matched skills that the CV only claims, with no project or job behind them."""

    graph = graph or get_graph()
    result = []

    for skill in matched_skills:
        item = evidence.get(skill_key(graph, skill)[0])

        if item is not None and item.level == EvidenceLevel.CLAIMED_ONLY:
            result.append(skill)

    return result

def collect_concepts_to_assess(
    hypotheses: list[RootCauseHypothesis],
) -> list[tuple[str, str, list[str]]]:
    """List the concepts worth testing, best first.

    Ranked by:
    1. how many gaps the concept could explain (one test covers more),
    2. concepts missing from the CV before concepts the CV mentions,
    3. nearest prerequisite first.
    """

    shared: dict[str, dict] = {}

    for hypothesis in hypotheses:
        for c in hypothesis.candidates:
            entry = shared.setdefault(
                c.concept_id,
                {"name": c.concept_name, "skills": [], "in_cv": c.in_cv, "depth": c.depth},
            )
            entry["depth"] = min(entry["depth"], c.depth)

            if hypothesis.gap_skill not in entry["skills"]:
                entry["skills"].append(hypothesis.gap_skill)

    ranked = sorted(
        shared.items(),
        key=lambda item: (
            -len(item[1]["skills"]),
            item[1]["in_cv"],
            item[1]["depth"],
            item[1]["name"],
        ),
    )

    return [(cid, e["name"], e["skills"]) for cid, e in ranked]


def collect_assessment_targets(result) -> list[str]:
    """Return the concepts that should be assessed, in priority order."""

    graph = get_graph()
    targets: list[str] = []

    def add(concept_id: str | None) -> None:
        if concept_id and concept_id in graph and concept_id not in targets:
            targets.append(concept_id)

    # First: skills required by the job but missing from the CV.
    for gap in result.skill_gaps:
        add(gap.concept_id)

    # Second: skills mentioned in the CV but needing verification.
    for skill in result.skills_to_verify:
        add(skill_key(graph, skill)[1])

    # Third: prerequisites that may explain the gaps.
    for concept_id, _, _ in collect_concepts_to_assess(
        result.root_cause_hypotheses
    ):
        add(concept_id)

    return targets
