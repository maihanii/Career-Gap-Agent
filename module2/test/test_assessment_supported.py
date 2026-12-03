from module2.career_discovery_agent import is_assessment_supported
from module2.schemas import CareerSchema


def test_data_career_is_supported():
    career = CareerSchema(
        career_id="1",
        title="data analyst",
        required_skills=["use databases", "apply statistical analysis techniques"],
        required_knowledge=["Python (computer programming)"],
    )

    assert is_assessment_supported(career) is True


def test_career_outside_the_graph_is_not_supported():
    career = CareerSchema(
        career_id="2",
        title="nurse",
        required_skills=["care for patients", "administer medication"],
    )

    assert is_assessment_supported(career) is False