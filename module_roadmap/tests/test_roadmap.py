from module_roadmap import (ReassessmentResult, RoadmapAgent, SkillUpdate, UserConstraints,
                            ValidatedGap, completion_percent, mark_progress, next_up, replan)
from module_roadmap.graph_provider import MockGraphProvider
from module_roadmap.mock_data import MOCK_GAPS, MOCK_GRAPH, MOCK_KNOWN_SKILLS, MOCK_RESOURCES
from module_roadmap.resource_provider import MockResourceProvider
from module_roadmap.utils import normalize_skill


def make_agent(graph=MOCK_GRAPH, resources=MOCK_RESOURCES):
    return RoadmapAgent(graph, resources)


def make_plan(**kw):
    return make_agent().generate("u1", "Data Analyst", MOCK_GAPS, MOCK_KNOWN_SKILLS,
                                 kw.pop("constraints", UserConstraints()), **kw)


def order_of(plan):
    return [normalize_skill(i.skill) for i in plan.all_items()]


def test_every_validated_gap_is_in_the_plan():
    plan = make_plan()
    skills = set(order_of(plan))
    assert {normalize_skill(g.skill) for g in MOCK_GAPS} <= skills


def test_prerequisites_come_first_and_unknown_ones_are_added():
    order = order_of(make_plan())
    assert "descriptive statistics" in order            # auto-added prerequisite
    assert order.index("descriptive statistics") < order.index("statistics") < order.index("a/b testing")
    assert order.index("pandas") < order.index("data visualization")


def test_known_prerequisite_is_not_added():
    assert "python" not in order_of(make_plan())          # user already knows Python


def test_low_confidence_gap_is_skipped_with_warning():
    gaps = [ValidatedGap(skill="Rust", target_level="beginner", confidence=0.2)]
    plan = make_agent().generate("u1", "X", gaps)
    assert plan.all_items() == []
    assert any("Rust" in w for w in plan.warnings)


def test_missing_resources_are_flagged_not_invented():
    gaps = [ValidatedGap(skill="Quantum", target_level="beginner")]
    plan = make_agent().generate("u1", "X", gaps)
    item = plan.all_items()[0]
    assert item.needs_resources and item.resources == [] and item.est_hours > 0


def test_phases_respect_capacity_and_weeks_are_continuous():
    plan = make_plan(constraints=UserConstraints(hours_per_week=8, weeks_per_phase=2))
    capacity = 8 * 2
    for phase in plan.phases[:-1]:                 # every closed phase reached capacity...
        assert phase.est_hours >= capacity
        # ...but would have been under it without its last item
        assert phase.est_hours - phase.items[-1].est_hours < capacity
    assert plan.phases[0].start_week == 1
    assert plan.total_weeks == plan.phases[-1].end_week


def test_deadline_warning():
    plan = make_plan(constraints=UserConstraints(hours_per_week=8, max_weeks=2))
    assert any("deadline" in w for w in plan.warnings)


def test_cycle_in_graph_does_not_crash():
    graph = MockGraphProvider({"A": ["B"], "B": ["A"]})
    gaps = [ValidatedGap(skill="A", target_level="beginner")]
    plan = RoadmapAgent(graph, MockResourceProvider({})).generate("u1", "X", gaps)
    assert {normalize_skill(i.skill) for i in plan.all_items()} == {"a", "b"}
    assert any("Circular" in w for w in plan.warnings)


def test_dict_gaps_are_accepted_through_the_adapter():
    raw = [{"name": "SQL", "user_level": 1, "required_level": "advanced", "requirement_type": "nice_to_have"}]
    plan = make_agent().generate("u1", "X", raw)
    item = plan.all_items()[0]
    assert item.current_level == "beginner" and item.importance == "preferred"


def test_progress_helpers():
    plan = make_plan()
    first = next_up(plan)
    assert first is not None and first.depends_on == []
    assert mark_progress(plan, first.skill, "done")
    assert 0 < completion_percent(plan) < 100
    assert mark_progress(plan, "not in plan", "done") is False


def test_replan_removes_closed_gaps_and_bumps_version():
    agent = make_agent()
    plan = make_plan()
    result = ReassessmentResult(skill_updates=[SkillUpdate(skill="SQL", new_level="advanced"),
                                               SkillUpdate(skill="Pandas", new_level="beginner")])
    new = replan(agent, plan, result)
    skills = set(order_of(new))
    assert new.version == plan.version + 1
    assert "sql" not in skills and "SQL" in new.completed_skills
    pandas = next(i for i in new.all_items() if i.skill == "Pandas")
    assert pandas.current_level == "beginner"             # starts from the new level


def test_replan_keeps_done_items_out_and_adds_new_gaps():
    agent = make_agent()
    plan = make_plan()
    mark_progress(plan, "Descriptive Statistics", "done")
    new_gap = ValidatedGap(skill="Tableau", target_level="beginner", severity=0.5)
    new = replan(agent, plan, ReassessmentResult(new_gaps=[new_gap]))
    skills = set(order_of(new))
    assert "descriptive statistics" not in skills and "tableau" in skills


def test_replan_only_suggests_resources_in_the_remaining_level_range():
    agent = make_agent()
    plan = make_plan()
    new = replan(agent, plan, ReassessmentResult(skill_updates=[SkillUpdate(skill="SQL", new_level="intermediate")]))
    sql = next(i for i in new.all_items() if i.skill == "SQL")
    assert [r.level for r in sql.resources] == ["advanced"]
