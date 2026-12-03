"""Turn the Gap Agent (module4) and the assessment (module5) into roadmap inputs.

What becomes a roadmap gap:
- a skill the job asks for and the CV does not show (module4 skill_gaps),
- a prerequisite the assessment confirmed as weak (module5 knowledge_gaps).

Suspected root causes that were never tested are NOT added as gaps,
because there is no evidence for them yet. They can still enter the plan
as prerequisites, through the knowledge graph.

What the user already knows:
- skills the CV supports (module4 skill_evidence),
- concepts the assessment cleared (module5 REJECTED results).
"""

import networkx as nx

from module3.graph_store import get_graph
from module4.schemas import EvidenceLevel, GapAnalysisResult, GapStatus, SkillGap
from module5.schemas import AssessmentReport, AssessmentSession, KnowledgeGap
from module6.schemas import (
    LEVEL_ORDER,
    ReassessmentResult,
    SkillUpdate,
    ValidatedGap,
)

TARGET_LEVEL = {"required": "intermediate", "preferred": "beginner"}
SEVERITY = {"required": 0.8, "preferred": 0.5}
CONFIRMED_SEVERITY = 1.0  

WEAK_TARGET_LEVEL = "intermediate"
KNOWN_AFTER_ASSESSMENT = "intermediate"

EVIDENCE_TO_LEVEL = {
    EvidenceLevel.CLAIMED_ONLY: "beginner",
    EvidenceLevel.TRAINED: "beginner",
    EvidenceLevel.USED_IN_PROJECT: "intermediate",
    EvidenceLevel.USED_IN_EXPERIENCE: "intermediate",
}


def gaps_from_skill_gaps(skill_gaps: list[SkillGap]) -> list[ValidatedGap]:
    """Missing job skills. "technology" requirements count as required."""

    gaps = []

    for gap in skill_gaps:
        importance = "preferred" if gap.requirement_type == "preferred" else "required"

        if gap.status == GapStatus.CONFIRMED:
            severity = CONFIRMED_SEVERITY
        else:
            severity = SEVERITY[importance]

        gaps.append(
            ValidatedGap(
                skill=gap.skill,
                concept_id=gap.concept_id,
                current_level="none",
                target_level=TARGET_LEVEL[importance],
                severity=severity,
                importance=importance,
                gap_type="missing",
                evidence=list(gap.evidence),
            )
        )

    return gaps


def weak_gap(
    concept_id: str,
    concept_name: str,
    asked: int,
    correct: int,
    explains: list[str] | None = None,
) -> ValidatedGap:
    """A concept the assessment confirmed as weak."""

    score = correct / asked if asked else 0.0
    evidence = [f"Assessment: {correct}/{asked} correct."]

    if explains:
        evidence.append(f"It may explain the gaps in: {', '.join(explains)}.")

    return ValidatedGap(
        skill=concept_name,
        concept_id=concept_id,
        current_level="none",
        target_level=WEAK_TARGET_LEVEL,
        severity=round(1 - score, 2),
        importance="required",
        gap_type="weak",
        evidence=evidence,
    )


def gaps_from_knowledge_gaps(knowledge_gaps: list[KnowledgeGap]) -> list[ValidatedGap]:
    return [
        weak_gap(gap.concept_id, gap.concept_name, gap.asked, gap.correct, gap.explains)
        for gap in knowledge_gaps
    ]


def _raise(known: dict[str, str], key: str, level: str) -> None:
    if LEVEL_ORDER[level] > LEVEL_ORDER[known.get(key, "none")]:
        known[key] = level


def cleared_concepts(
    session: AssessmentSession | None,
    graph: nx.DiGraph | None = None,
) -> set[str]:
    """Concepts the user showed they know, plus everything those concepts build on.

    Same rule as the adaptive assessment: if you know A/B Testing you know
    Statistics too, so it was never asked. A concept the assessment found
    weak is never treated as known.
    """

    if session is None:
        return set()

    graph = graph if graph is not None else get_graph()
    known = set()
    weak = set()

    for concept_id, result in session.results.items():
        if result.status == GapStatus.REJECTED:
            known.add(concept_id)

            if concept_id in graph:
                known |= nx.descendants(graph, concept_id)

        elif result.status == GapStatus.VALIDATED:
            weak.add(concept_id)

    return known - weak


def known_levels(
    analysis: GapAnalysisResult,
    session: AssessmentSession | None = None,
    graph: nx.DiGraph | None = None,
) -> dict[str, str]:
    """What the user already knows, keyed by concept id (or skill key)."""

    known: dict[str, str] = {}

    for item in analysis.skill_evidence:
        _raise(known, item.key, EVIDENCE_TO_LEVEL[item.level])

    for concept_id in cleared_concepts(session, graph):
        _raise(known, concept_id, KNOWN_AFTER_ASSESSMENT)

    return known


def roadmap_inputs(
    analysis: GapAnalysisResult,
    report: AssessmentReport | None = None,
    session: AssessmentSession | None = None,
    graph: nx.DiGraph | None = None,
) -> tuple[list[ValidatedGap], dict[str, str]]:
    """Return (gaps, known skills) ready for generate_roadmap.

    report and session are optional: without them the roadmap is built
    from the missing job skills only.
    """

    gaps = gaps_from_skill_gaps(analysis.skill_gaps)

    if report is not None:
        gaps += gaps_from_knowledge_gaps(report.knowledge_gaps)

    known = known_levels(analysis, session, graph)
    cleared = cleared_concepts(session, graph)

    for gap in gaps:
        if not gap.concept_id:
            continue

        if gap.gap_type == "weak" or gap.concept_id not in cleared:
            # The gap wins over what the CV claims.
            known.pop(gap.concept_id, None)
        # A missing job skill that the assessment cleared stays known,
        # so the roadmap skips it.

    return gaps, known


def reassessment_from_session(session: AssessmentSession) -> ReassessmentResult:
    """Use a new module5 assessment (on roadmap concepts) as a reassessment."""

    updates = []
    new_gaps = []

    for concept_id, result in session.results.items():
        if result.status == GapStatus.REJECTED:
            updates.append(SkillUpdate(skill=concept_id, new_level=KNOWN_AFTER_ASSESSMENT))

        elif result.status == GapStatus.VALIDATED:
            new_gaps.append(
                weak_gap(concept_id, result.concept_name, result.asked, result.correct)
            )

    return ReassessmentResult(skill_updates=updates, new_gaps=new_gaps)