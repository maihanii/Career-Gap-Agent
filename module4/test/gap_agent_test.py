import pytest

from module4.gap_analyzer import (
    analyze_gaps,
    estimate_years_of_experience,
    find_experience_gap,
    find_skill_gaps,
    parse_date,
)
from module4.gap_agent import run_gap_analysis
from module4.root_cause import (
    build_root_cause_hypotheses,
    collect_concepts_to_assess,
)
from module4.schemas import GapStatus, JobRequirements


def job(**kwargs):
    return JobRequirements(**kwargs)


def gap_by_skill(result, skill):
    return next(g for g in result.skill_gaps if g.skill == skill)


def test_parse_date_formats():
    assert parse_date("March 2022") == (2022, 3)
    assert parse_date("2023-06") == (2023, 6)
    assert parse_date("06/2023") == (2023, 6)
    assert parse_date("2021") == (2021, 1)
    assert parse_date("not a date") is None
    assert parse_date(None) is None


def test_estimate_years_adds_readable_items_only():
    experience = [
        {"start_date": "2020-01", "end_date": "2021-01"},
        {"start_date": "2022-01", "end_date": "2022-07"},
        {"start_date": None, "end_date": "2023-01"},
    ]
    assert estimate_years_of_experience(experience) == 1.5


def test_estimate_years_unknown_when_unreadable():
    assert estimate_years_of_experience([]) is None
    assert estimate_years_of_experience([{"start_date": "?", "end_date": "?"}]) is None


def test_same_concept_different_names_matches():
    matched, gaps = find_skill_gaps(
        job(required_skills=["Python"]),
        ["Python Programming"],
    )
    assert matched == ["Python"]
    assert gaps == []


def test_related_skill_is_not_enough():
    matched, gaps = find_skill_gaps(
        job(required_skills=["Statistics"]),
        ["Machine Learning"],
    )
    assert matched == []
    assert [g.skill for g in gaps] == ["Statistics"]


def test_gap_records_concept_and_evidence():
    _, gaps = find_skill_gaps(job(required_skills=["A/B Testing"]), ["Python"])
    assert gaps[0].concept_id == "ab_testing"
    assert gaps[0].evidence


def test_duplicate_skills_are_counted_once():
    matched, gaps = find_skill_gaps(
        job(required_skills=["Python"], technologies=["python"]),
        ["SQL"],
    )
    assert len(gaps) == 1


def test_without_feedback_nothing_is_confirmed():
    result = analyze_gaps(job(required_skills=["SQL", "AWS"]), ["Python"])
    assert result.confirmed_reasons == []
    assert all(g.status == GapStatus.POTENTIAL for g in result.skill_gaps)
    assert len(result.potential_factors) == 2


def test_feedback_confirms_only_the_named_skill():
    result = analyze_gaps(
        job(required_skills=["SQL", "AWS"]),
        ["Python"],
        feedback=["Lack of SQL experience"],
    )
    assert result.confirmed_reasons == ["Lack of SQL experience"]
    assert gap_by_skill(result, "SQL").status == GapStatus.CONFIRMED
    assert gap_by_skill(result, "AWS").status == GapStatus.POTENTIAL
    assert len(result.potential_factors) == 1


def test_experience_gap_rules():
    required = job(min_years_experience=3)

    gap = find_experience_gap(required, 1.0)
    assert gap.required_years == 3 and gap.user_years == 1.0

    assert find_experience_gap(required, 3.0) is None

    unknown = find_experience_gap(required, None)
    assert unknown is not None and unknown.user_years is None

    assert find_experience_gap(job(), 1.0) is None


def test_skill_not_in_graph_gets_no_hypothesis():
    result = analyze_gaps(job(required_skills=["Photoshop"]), ["Python"])
    assert result.skill_gaps[0].concept_id is None
    assert build_root_cause_hypotheses(result.skill_gaps) == []


def test_hypotheses_are_suspected_with_candidates():
    result = analyze_gaps(job(required_skills=["A/B Testing"]), ["Python"])
    hypotheses = build_root_cause_hypotheses(result.skill_gaps)

    assert len(hypotheses) == 1
    assert hypotheses[0].status == GapStatus.SUSPECTED
    assert {c.concept_id for c in hypotheses[0].candidates} >= {
        "hypothesis_testing",
        "basic_probability",
    }


def test_max_depth_limits_hypothesis_candidates():
    result = analyze_gaps(job(required_skills=["A/B Testing"]), ["Python"])
    hypotheses = build_root_cause_hypotheses(result.skill_gaps, max_depth=1)
    assert {c.concept_id for c in hypotheses[0].candidates} == {
        "hypothesis_testing",
        "experiment_design",
    }


def test_shared_concepts_are_tested_first():
    result = analyze_gaps(
        job(required_skills=["A/B Testing", "Experiment Design"]),
        ["Python"],
    )
    hypotheses = build_root_cause_hypotheses(result.skill_gaps)
    targets = collect_concepts_to_assess(hypotheses)

    counts = [len(skills) for _, _, skills in targets]
    assert counts == sorted(counts, reverse=True)
    assert counts[0] == 2


def test_run_gap_analysis_end_to_end_without_llm():
    cv = {
        "all_skills": ["Python Programming", "SQL"],
        "skills": ["SQL"],
        "experience": [{"start_date": "2024-01", "end_date": "2024-07"}],
    }
    result = run_gap_analysis(
        job(
            job_title="Data Analyst",
            required_skills=["Python", "A/B Testing"],
            min_years_experience=2,
        ),
        cv,
        cv_id=5,
    )

    assert result.cv_id == 5
    assert result.matched_skills == ["Python"]
    assert [g.skill for g in result.skill_gaps] == ["A/B Testing"]
    assert result.experience_gap.user_years == 0.5
    assert len(result.root_cause_hypotheses) == 1


def test_cv_without_skills_is_rejected():
    with pytest.raises(ValueError, match="No skills"):
        run_gap_analysis(job(required_skills=["SQL"]), {"skills": []})