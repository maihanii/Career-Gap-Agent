import pytest

from module4.gap_agent import run_gap_analysis
from module4.root_cause import collect_concepts_to_assess
from module4.schemas import (
    EvidenceLevel,
    GapAnalysisResult,
    GapStatus,
    JobRequirements,
    SkillEvidence,
    SkillGap,
)
from module5.assessment_session import next_question, start_session, submit_answer
from module5.schemas import AssessmentReport, AssessmentSession, ConceptResult, KnowledgeGap
from module5.validator import apply_results, build_report
from module6.gap_adapter import (
    gaps_from_skill_gaps,
    reassessment_from_session,
    roadmap_inputs,
)
from module6.progress import replan
from module6.resources import ResourceCatalog
from module6.roadmap_agent import generate_roadmap


def test_missing_job_skills_become_gaps():
    gaps = gaps_from_skill_gaps(
        [
            SkillGap(skill="SQL", concept_id="sql", requirement_type="required"),
            SkillGap(skill="Docker", requirement_type="preferred"),
            SkillGap(skill="AWS", requirement_type="technology", status=GapStatus.CONFIRMED),
        ]
    )

    sql, docker, aws = gaps

    assert (sql.importance, sql.target_level, sql.gap_type) == ("required", "intermediate", "missing")
    assert (docker.importance, docker.target_level) == ("preferred", "beginner")
    assert aws.importance == "required" and aws.severity == 1.0


def test_weak_concept_overrides_what_the_cv_claims():
    analysis = GapAnalysisResult(
        skill_evidence=[
            SkillEvidence(skill="Statistics", key="statistics", concept_id="statistics",
                          level=EvidenceLevel.USED_IN_PROJECT),
            SkillEvidence(skill="Python", key="python", concept_id="python",
                          level=EvidenceLevel.CLAIMED_ONLY),
        ]
    )
    report = AssessmentReport(
        knowledge_gaps=[
            KnowledgeGap(concept_id="statistics", concept_name="Statistics",
                         explains=["A/B Testing"], asked=2, correct=0)
        ]
    )
    session = AssessmentSession(
        results={
            "statistics": ConceptResult(concept_id="statistics", concept_name="Statistics",
                                        status=GapStatus.VALIDATED),
            "probability": ConceptResult(concept_id="probability", concept_name="Probability",
                                         status=GapStatus.REJECTED),
        }
    )

    gaps, known = roadmap_inputs(analysis, report, session)

    assert [g.concept_id for g in gaps] == ["statistics"]
    assert gaps[0].gap_type == "weak" and gaps[0].severity == 1.0
    assert "statistics" not in known  # the assessment wins over the CV
    # probability is known, so basic_probability (what it builds on) is known too
    assert known == {
        "python": "beginner",
        "probability": "intermediate",
        "basic_probability": "intermediate",
    }


def test_knowing_an_advanced_concept_clears_its_prerequisites():
    analysis = GapAnalysisResult(
        skill_gaps=[
            SkillGap(skill="A/B Testing", concept_id="ab_testing"),
            SkillGap(skill="Statistics", concept_id="statistics"),
        ]
    )
    session = AssessmentSession(
        results={
            "ab_testing": ConceptResult(concept_id="ab_testing", concept_name="A/B Testing",
                                        asked=2, correct=2, status=GapStatus.REJECTED),
        }
    )

    gaps, known = roadmap_inputs(analysis, AssessmentReport(), session)
    roadmap = generate_roadmap(gaps, known, catalog=ResourceCatalog())

    # Statistics was never asked: knowing A/B Testing proves it.
    assert known["statistics"] == "intermediate"
    assert roadmap.all_items() == []


def test_missing_skill_cleared_by_the_assessment_is_not_planned():
    analysis = GapAnalysisResult(
        skill_gaps=[SkillGap(skill="Statistics", concept_id="statistics")]
    )
    session = AssessmentSession(
        results={
            "statistics": ConceptResult(concept_id="statistics", concept_name="Statistics",
                                        asked=2, correct=2, status=GapStatus.REJECTED),
        }
    )

    gaps, known = roadmap_inputs(analysis, AssessmentReport(), session)
    roadmap = generate_roadmap(gaps, known, catalog=ResourceCatalog())

    assert known["statistics"] == "intermediate"
    assert roadmap.all_items() == []


def test_reassessment_from_session():
    session = AssessmentSession(
        results={
            "sql": ConceptResult(concept_id="sql", concept_name="SQL", asked=2, correct=2,
                                 status=GapStatus.REJECTED),
            "numpy": ConceptResult(concept_id="numpy", concept_name="NumPy", asked=2, correct=0,
                                   status=GapStatus.VALIDATED),
        }
    )

    result = reassessment_from_session(session)

    assert [u.skill for u in result.skill_updates] == ["sql"]
    assert [g.concept_id for g in result.new_gaps] == ["numpy"]


@pytest.mark.integration  # needs the real (private) question bank
def test_full_pipeline_module4_to_module6():
    """Real graph and real question bank: gap analysis -> assessment -> roadmap."""

    job = JobRequirements(
        job_title="Data Analyst",
        required_skills=["SQL", "Python", "A/B Testing", "Statistics"],
        preferred_skills=["Tableau"],
    )
    extracted = {
        "all_skills": ["Python", "Pandas", "SQL"],
        "projects": [{"title": "Sales dashboard", "description": "Used Python and Pandas."}],
    }

    analysis = run_gap_analysis(job, extracted)
    targets = [cid for cid, _, _ in collect_concepts_to_assess(analysis.root_cause_hypotheses)]
    session = start_session(targets)

    # The user gets every question wrong: weaknesses are confirmed.
    while True:
        question = next_question(session)

        if question is None:
            break

        wrong = (question.correct_index + 1) % len(question.options)
        submit_answer(session, question, wrong)

    report = build_report(apply_results(analysis.root_cause_hypotheses, session), session)
    gaps, known = roadmap_inputs(analysis, report, session)

    roadmap = generate_roadmap(
        gaps, known, target_career="Data Analyst", catalog=ResourceCatalog()
    )
    keys = [item.key for item in roadmap.all_items()]

    # every missing job skill and every confirmed weak concept is planned
    for gap in gaps:
        assert (gap.concept_id or gap.skill.casefold()) in keys

    # prerequisites always come before the skills that need them
    position = {key: index for index, key in enumerate(keys)}
    for item in roadmap.all_items():
        for prereq in item.depends_on:
            assert position[prereq] < position[item.key]

    # a reassessment that clears everything closes the plan
    for result in session.results.values():
        result.status = GapStatus.REJECTED

    cleared = replan(roadmap, reassessment_from_session(session), catalog=ResourceCatalog())
    assert cleared.version == 2
    assert len(cleared.all_items()) < len(roadmap.all_items())