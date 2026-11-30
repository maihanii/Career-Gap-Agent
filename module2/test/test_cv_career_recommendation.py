import pytest
from unittest.mock import patch

from module2.cv_career_recommendation import (
    _clean_skills,
    get_career_recommendations,
)


def test_clean_skills_removes_duplicates():
    result = _clean_skills(
        ["Python", "SQL", "python", " SQL "],
        "skills"
    )

    assert result == ["Python", "SQL"]


def test_clean_skills_removes_empty_values():
    result = _clean_skills(
        ["Python", "", "  ", "SQL"],
        "skills"
    )

    assert result == ["Python", "SQL"]


def test_clean_skills_rejects_invalid_format():
    with pytest.raises(ValueError):
        _clean_skills("Python", "skills")


def test_missing_cv_raises_error():
    with patch(
        "module2.cv_career_recommendation.get_cv",
        return_value=None
    ):
        with pytest.raises(ValueError, match="was not found"):
            get_career_recommendations(cv_id=999)


def test_cv_without_skills_raises_error():
    with patch(
        "module2.cv_career_recommendation.get_cv",
        return_value={"extracted_data": {}}
    ):
        with pytest.raises(ValueError, match="No skills"):
            get_career_recommendations(cv_id=1)