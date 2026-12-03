import networkx as nx

from module3.graph_store import build_graph
from module3.schemas import Concept, KnowledgeGraphData, Prerequisite
from module6.progress import completion_percent, mark_progress, next_up, replan
from module6.resources import ResourceCatalog
from module6.roadmap_agent import generate_roadmap
from module6.schemas import (
    ReassessmentResult,
    Resource,
    SkillUpdate,
    UserConstraints,
    ValidatedGap,
)


def make_graph():
    names = {
        "python": "Python",
        "pandas": "Pandas",
        "data_visualization": "Data Visualization",
        "descriptive_statistics": "Descriptive Statistics",
        "statistics": "Statistics",
        "ab_testing": "A/B Testing",
        "sql": "SQL",
    }

    return build_graph(
        KnowledgeGraphData(
            concepts=[Concept(concept_id=cid, name=name) for cid, name in names.items()],
            prerequisites=[
                Prerequisite(concept_id="statistics", requires_id="descriptive_statistics"),
                Prerequisite(concept_id="ab_testing", requires_id="statistics"),
                Prerequisite(concept_id="data_visualization", requires_id="pandas"),
                Prerequisite(concept_id="pandas", requires_id="python"),
            ],
        )
    )


def resource(concept_id, number, level, hours, kind="course"):
    return Resource(
        resource_id=f"{concept_id}-{number}",
        concept_id=concept_id,
        title=f"{concept_id} {level}",
        level=level,
        est_hours=hours,
        type=kind,
    )


def make_catalog():
    return ResourceCatalog(
        resources=[
            resource("sql", 1, "beginner", 8),
            resource("sql", 2, "intermediate", 12),
            resource("sql", 3, "advanced", 10),
            resource("sql", 4, "intermediate", 6, "video"),
            resource("pandas", 1, "beginner", 6),
            resource("pandas", 2, "intermediate", 10),
            resource("data_visualization", 1, "beginner", 5),
            resource("data_visualization", 2, "intermediate", 8),
            resource("statistics", 1, "beginner", 8),
            resource("statistics", 2, "intermediate", 10),
            resource("descriptive_statistics", 1, "beginner", 4),
            resource("ab_testing", 1, "beginner", 5, "article"),
        ]
    )


GAPS = [
    ValidatedGap(skill="SQL", concept_id="sql", current_level="beginner",
                 target_level="advanced", severity=0.8, gap_type="weak",
                 evidence=["Assessment: 1/4 correct."]),
    ValidatedGap(skill="Pandas", concept_id="pandas", target_level="intermediate", severity=0.7),
    ValidatedGap(skill="Data Visualization", concept_id="data_visualization",
                 target_level="intermediate", severity=0.6),
    ValidatedGap(skill="Statistics", concept_id="statistics",
                 target_level="intermediate", severity=0.6),
    ValidatedGap(skill="A/B Testing", concept_id="ab_testing", target_level="beginner",
                 severity=0.4, importance="preferred"),
]

KNOWN = {"Python": "intermediate"}


def make_plan(gaps=GAPS, known=KNOWN, constraints=None, graph=None):
    return generate_roadmap(
        gaps=gaps,
        known_skills=known,
        target_career="Data Analyst",
        constraints=constraints,
        graph=graph if graph is not None else make_graph(),
        catalog=make_catalog(),
    )


def order_of(plan):
    return [item.key for item in plan.all_items()]


def test_every_gap_is_in_the_plan():
    keys = set(order_of(make_plan()))

    assert {gap.concept_id for gap in GAPS} <= keys


def test_prerequisites_come_first_and_unknown_ones_are_added():
    order = order_of(make_plan())

    assert "descriptive_statistics" in order  # added from the graph
    assert order.index("descriptive_statistics") < order.index("statistics") < order.index("ab_testing")
    assert order.index("pandas") < order.index("data_visualization")


def test_known_prerequisite_is_not_added():
    assert "python" not in order_of(make_plan())


def test_known_skill_by_alias_or_name_uses_the_concept_key():
    plan = make_plan(known={"python": "beginner"})

    assert "python" not in order_of(plan)


def test_low_confidence_gap_is_skipped_with_warning():
    gaps = [ValidatedGap(skill="Rust", target_level="beginner", confidence=0.2)]
    plan = make_plan(gaps=gaps)

    assert plan.all_items() == []
    assert any("Rust" in w for w in plan.warnings)


def test_skill_outside_the_graph_still_gets_an_item():
    gaps = [ValidatedGap(skill="Quantum Computing", target_level="beginner")]
    plan = make_plan(gaps=gaps)
    item = plan.all_items()[0]

    assert item.key == "quantum computing"
    assert item.needs_resources and item.resources == [] and item.est_hours > 0
    assert any("Quantum Computing" in w for w in plan.warnings)


def test_duplicate_gaps_are_merged_and_keep_all_evidence():
    gaps = [
        ValidatedGap(skill="Statistics", concept_id="statistics", target_level="intermediate",
                     severity=0.8, evidence=["Listed as required in the job description."]),
        ValidatedGap(skill="Statistics", concept_id="statistics", current_level="beginner",
                     target_level="intermediate", severity=0.9, gap_type="weak",
                     evidence=["Assessment: 0/2 correct."]),
    ]
    plan = make_plan(gaps=gaps)
    item = next(i for i in plan.all_items() if i.key == "statistics")

    assert item.current_level == "beginner"  # the more severe gap wins
    assert "Assessment: 0/2 correct." in item.reason
    assert "Listed as required" in item.reason


def test_phases_respect_capacity_and_weeks_are_continuous():
    plan = make_plan(constraints=UserConstraints(hours_per_week=8, weeks_per_phase=2))
    capacity = 8 * 2

    for phase in plan.phases[:-1]:
        assert phase.est_hours >= capacity
        assert phase.est_hours - phase.items[-1].est_hours < capacity

    assert plan.phases[0].start_week == 1
    assert plan.total_weeks == plan.phases[-1].end_week


def test_deadline_warning():
    plan = make_plan(constraints=UserConstraints(hours_per_week=8, max_weeks=2))

    assert any("deadline" in w for w in plan.warnings)


def test_cycle_in_graph_does_not_crash():
    graph = nx.DiGraph()
    graph.add_node("a", concept=Concept(concept_id="a", name="A"))
    graph.add_node("b", concept=Concept(concept_id="b", name="B"))
    graph.add_edge("a", "b")
    graph.add_edge("b", "a")

    gaps = [ValidatedGap(skill="A", concept_id="a", target_level="beginner")]
    plan = generate_roadmap(gaps, graph=graph, catalog=ResourceCatalog())

    assert set(order_of(plan)) == {"a", "b"}
    assert any("Circular" in w for w in plan.warnings)


def test_llm_failure_falls_back_to_the_template():
    def broken_llm(prompt):
        raise RuntimeError("no API key")

    plan = generate_roadmap(
        GAPS, KNOWN, graph=make_graph(), catalog=make_catalog(), llm_call=broken_llm
    )

    assert all(item.reason for item in plan.all_items())


def test_progress_helpers():
    plan = make_plan()
    first = next_up(plan)

    assert first is not None and first.depends_on == []
    assert mark_progress(plan, first.skill, "done")
    assert 0 < completion_percent(plan) < 100
    assert mark_progress(plan, "not in plan", "done") is False


def test_next_up_waits_for_prerequisites():
    plan = make_plan()

    for item in plan.all_items():
        if item.key not in ("descriptive_statistics", "statistics", "ab_testing"):
            mark_progress(plan, item.key, "done")

    assert next_up(plan).key == "descriptive_statistics"

    mark_progress(plan, "descriptive_statistics", "done")
    assert next_up(plan).key == "statistics"


def test_replan_removes_closed_gaps_and_bumps_version():
    plan = make_plan()
    result = ReassessmentResult(
        skill_updates=[
            SkillUpdate(skill="SQL", new_level="advanced"),
            SkillUpdate(skill="pandas", new_level="beginner"),
        ]
    )
    new = replan(plan, result, graph=make_graph(), catalog=make_catalog())

    assert new.version == plan.version + 1
    assert "sql" not in order_of(new) and "SQL" in new.completed_skills

    pandas = next(item for item in new.all_items() if item.key == "pandas")
    assert pandas.current_level == "beginner"


def test_replan_keeps_done_items_out_and_adds_new_gaps():
    plan = make_plan()
    mark_progress(plan, "Descriptive Statistics", "done")

    new_gap = ValidatedGap(skill="Tableau", target_level="beginner", severity=0.5)
    new = replan(plan, ReassessmentResult(new_gaps=[new_gap]), graph=make_graph(), catalog=make_catalog())

    keys = order_of(new)
    assert "descriptive_statistics" not in keys and "tableau" in keys


def test_replan_reopens_a_done_skill_that_the_reassessment_found_weak():
    plan = make_plan()
    mark_progress(plan, "Descriptive Statistics", "done")

    still_weak = ValidatedGap(
        skill="Descriptive Statistics",
        concept_id="descriptive_statistics",
        target_level="intermediate",
        gap_type="weak",
    )
    new = replan(plan, ReassessmentResult(new_gaps=[still_weak]),
                 graph=make_graph(), catalog=make_catalog())

    assert "descriptive_statistics" in order_of(new)
    assert "Descriptive Statistics" not in new.completed_skills


def test_replan_only_suggests_resources_in_the_remaining_level_range():
    plan = make_plan()
    result = ReassessmentResult(skill_updates=[SkillUpdate(skill="SQL", new_level="intermediate")])
    new = replan(plan, result, graph=make_graph(), catalog=make_catalog())

    sql = next(item for item in new.all_items() if item.key == "sql")
    assert [r.level for r in sql.resources] == ["advanced"]