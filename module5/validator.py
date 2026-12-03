"""Turn assessment results into validated or rejected root-cause hypotheses."""

from module4.schemas import GapStatus, RootCauseHypothesis
from module5.schemas import AssessmentReport, AssessmentSession, KnowledgeGap

DECIDED = (GapStatus.VALIDATED, GapStatus.REJECTED)


def apply_results(
    hypotheses: list[RootCauseHypothesis],
    session: AssessmentSession,
) -> list[RootCauseHypothesis]:
    """Return updated copies of the hypotheses. The originals are not changed."""

    updated = [hypothesis.model_copy(deep=True) for hypothesis in hypotheses]

    for hypothesis in updated:
        for candidate in hypothesis.candidates:
            result = session.results.get(candidate.concept_id)

            if result is not None and result.status in DECIDED:
                candidate.status = result.status

        skill_result = session.results.get(hypothesis.concept_id)

        if skill_result is not None and skill_result.status in DECIDED:
            hypothesis.status = skill_result.status
        else:
            statuses = [candidate.status for candidate in hypothesis.candidates]

            if GapStatus.VALIDATED in statuses:
                hypothesis.status = GapStatus.VALIDATED
            elif statuses and all(
                status == GapStatus.REJECTED for status in statuses
            ):
                hypothesis.status = GapStatus.REJECTED

    return updated


def build_report(
    hypotheses: list[RootCauseHypothesis],
    session: AssessmentSession,
) -> AssessmentReport:
    """Summarize the assessment."""

    gaps: dict[str, KnowledgeGap] = {}
    cleared: set[str] = set()
    untested: set[str] = set()

    for hypothesis in hypotheses:
        skill_result = session.results.get(hypothesis.concept_id)

        if skill_result is not None:
            if skill_result.status == GapStatus.VALIDATED:
                gaps[hypothesis.concept_id] = KnowledgeGap(
                    concept_id=hypothesis.concept_id,
                    concept_name=hypothesis.gap_skill,
                    asked=skill_result.asked,
                    correct=skill_result.correct,
                )
            elif skill_result.status == GapStatus.REJECTED:
                cleared.add(hypothesis.gap_skill)

        # Report prerequisite concepts.
        for candidate in hypothesis.candidates:
            if candidate.status == GapStatus.VALIDATED:
                gap = gaps.get(candidate.concept_id)

                if gap is None:
                    result = session.results.get(candidate.concept_id)

                    gap = KnowledgeGap(
                        concept_id=candidate.concept_id,
                        concept_name=candidate.concept_name,
                        asked=result.asked if result else 0,
                        correct=result.correct if result else 0,
                    )
                    gaps[candidate.concept_id] = gap

                if hypothesis.gap_skill not in gap.explains:
                    gap.explains.append(hypothesis.gap_skill)

            elif candidate.status == GapStatus.REJECTED:
                cleared.add(candidate.concept_name)

            else:
                untested.add(candidate.concept_name)

    # Concepts that were tested but belong to no hypothesis
    # (for example a missing job skill like SQL with no prerequisites).
    reported = {h.concept_id for h in hypotheses} | {
        c.concept_id for h in hypotheses for c in h.candidates
    }

    for concept_id, result in session.results.items():
        if concept_id in reported:
            continue

        if result.status == GapStatus.VALIDATED:
            gaps[concept_id] = KnowledgeGap(
                concept_id=concept_id,
                concept_name=result.concept_name,
                asked=result.asked,
                correct=result.correct,
            )
        elif result.status == GapStatus.REJECTED:
            cleared.add(result.concept_name)

    return AssessmentReport(
        cv_id=session.cv_id,
        questions_asked=len(session.answers),
        knowledge_gaps=sorted(
            gaps.values(),
            key=lambda g: (-len(g.explains), g.concept_name),
        ),
        cleared_concepts=sorted(cleared),
        untested_concepts=sorted(untested),
    )