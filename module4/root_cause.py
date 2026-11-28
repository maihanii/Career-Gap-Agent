"""Ask the knowledge graph for possible root causes of each skill gap.

These are hypotheses (status: suspected). A prerequisite becomes a
validated gap only after assessment evidence exists.
"""

import networkx as nx

from module3.graph_store import get_graph
from module3.knowledge_agent import get_root_cause_candidates
from module4.schemas import GapStatus, RootCauseHypothesis, SkillGap


def build_root_cause_hypotheses(
    gaps: list[SkillGap],
    graph: nx.DiGraph | None = None,
    max_depth: int | None = None,
) -> list[RootCauseHypothesis]:
    """Create one hypothesis per gap that exists in the knowledge graph.

    Gaps whose skill is not in the graph get no hypothesis, because the
    system has no verified prerequisites for them.
    """

    graph = graph or get_graph()
    hypotheses = []

    for gap in gaps:
        if not gap.concept_id:
            continue

        candidates = get_root_cause_candidates(
            graph,
            gap.concept_id,
            max_depth=max_depth,
        )

        if not candidates:
            continue

        hypotheses.append(
            RootCauseHypothesis(
                gap_skill=gap.skill,
                concept_id=gap.concept_id,
                status=GapStatus.SUSPECTED,
                candidates=candidates,
            )
        )

    return hypotheses


def collect_concepts_to_assess(
    hypotheses: list[RootCauseHypothesis],
) -> list[tuple[str, str, list[str]]]:
    """List the concepts worth testing, most shared first.

    Returns (concept_id, concept_name, gap_skills) tuples. A concept that
    could explain several gaps comes first, so one assessment covers more.
    """

    shared: dict[str, tuple[str, list[str]]] = {}

    for hypothesis in hypotheses:
        for candidate in hypothesis.candidates:
            name, skills = shared.setdefault(
                candidate.concept_id,
                (candidate.concept_name, []),
            )

            if hypothesis.gap_skill not in skills:
                skills.append(hypothesis.gap_skill)

    ranked = [
        (concept_id, name, skills)
        for concept_id, (name, skills) in shared.items()
    ]

    ranked.sort(key=lambda item: (-len(item[2]), item[1]))

    return ranked