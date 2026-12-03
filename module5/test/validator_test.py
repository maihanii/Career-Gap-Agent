from module4.schemas import GapStatus, HypothesisCandidate, RootCauseHypothesis
from module5.schemas import AssessmentSession, ConceptResult
from module5.validator import apply_results, build_report


def candidate(concept_id: str, name: str) -> HypothesisCandidate:
    return HypothesisCandidate(concept_id=concept_id, concept_name=name, depth=1)


def hypothesis(skill: str, candidates: list[HypothesisCandidate]) -> RootCauseHypothesis:
    return RootCauseHypothesis(
        gap_skill=skill, concept_id=skill.lower(), candidates=candidates
    )


def session_with(statuses: dict[str, GapStatus]) -> AssessmentSession:
    session = AssessmentSession()

    for concept_id, status in statuses.items():
        weak = status == GapStatus.VALIDATED

        session.results[concept_id] = ConceptResult(
            concept_id=concept_id,
            concept_name=concept_id,
            asked=2,
            correct=0 if weak else 2,
            status=status,
        )

    return session


def test_one_validated_candidate_validates_the_hypothesis():
    h = hypothesis("A/B Testing", [candidate("statistics", "Statistics"),
                                   candidate("probability", "Probability")])
    session = session_with({
        "statistics": GapStatus.VALIDATED,
        "probability": GapStatus.REJECTED,
    })

    [result] = apply_results([h], session)

    assert result.status == GapStatus.VALIDATED
    assert [c.status for c in result.candidates] == [
        GapStatus.VALIDATED,
        GapStatus.REJECTED,
    ]


def test_all_candidates_rejected_rejects_the_hypothesis():
    h = hypothesis("A/B Testing", [candidate("statistics", "Statistics")])
    session = session_with({"statistics": GapStatus.REJECTED})

    [result] = apply_results([h], session)

    assert result.status == GapStatus.REJECTED


def test_untested_candidate_keeps_the_hypothesis_suspected():
    h = hypothesis("A/B Testing", [candidate("statistics", "Statistics"),
                                   candidate("probability", "Probability")])
    session = session_with({"statistics": GapStatus.REJECTED})

    [result] = apply_results([h], session)

    assert result.status == GapStatus.SUSPECTED
    assert result.candidates[1].status == GapStatus.SUSPECTED


def test_original_hypotheses_are_not_changed():
    h = hypothesis("A/B Testing", [candidate("statistics", "Statistics")])
    session = session_with({"statistics": GapStatus.VALIDATED})

    apply_results([h], session)

    assert h.status == GapStatus.SUSPECTED
    assert h.candidates[0].status == GapStatus.SUSPECTED


def test_report_groups_gaps_and_separates_untested():
    h1 = hypothesis("A/B Testing", [candidate("statistics", "Statistics"),
                                    candidate("calculus", "Calculus")])
    h2 = hypothesis("Hypothesis Testing", [candidate("statistics", "Statistics"),
                                           candidate("probability", "Probability")])
    session = session_with({
        "statistics": GapStatus.VALIDATED,
        "calculus": GapStatus.REJECTED,
    })

    updated = apply_results([h1, h2], session)
    report = build_report(updated, session)

    assert len(report.knowledge_gaps) == 1
    assert report.knowledge_gaps[0].concept_id == "statistics"
    assert report.knowledge_gaps[0].explains == ["A/B Testing", "Hypothesis Testing"]
    assert report.cleared_concepts == ["Calculus"]
    assert report.untested_concepts == ["Probability"]


def test_assessed_missing_skill_updates_hypothesis_status():
    h = hypothesis(
        "Deep Learning",
        [candidate("neural_networks", "Neural Networks")],
    )
    h.concept_id = "deep_learning"

    session = session_with({
        "deep_learning": GapStatus.VALIDATED,
        "neural_networks": GapStatus.REJECTED,
    })

    [result] = apply_results([h], session)

    assert result.status == GapStatus.VALIDATED
    assert result.candidates[0].status == GapStatus.REJECTED


def test_tested_concept_without_hypothesis_is_reported():
    # SQL was a missing job skill with no prerequisites, so it has no hypothesis.
    session = session_with({"sql": GapStatus.VALIDATED, "python": GapStatus.REJECTED})

    report = build_report([], session)

    assert [gap.concept_id for gap in report.knowledge_gaps] == ["sql"]
    assert report.cleared_concepts == ["python"]

def test_confidence_grows_with_correct_answers():
    from module5.schemas import knowledge_confidence

    assert knowledge_confidence(0, 0) == 50.0
    assert knowledge_confidence(2, 0) == 25.0
    assert knowledge_confidence(3, 3) == 80.0
    assert knowledge_confidence(4, 1) < knowledge_confidence(4, 3)


def test_report_gaps_carry_confidence():
    session = session_with({"sql": GapStatus.VALIDATED})

    report = build_report([], session)

    assert report.knowledge_gaps[0].confidence == 25.0