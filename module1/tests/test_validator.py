from module1.validator import is_skill_supported


def test_skill_split_across_lines_is_supported():
    assert is_skill_supported("Machine Learning", "Skills: Machine\nLearning, SQL")


def test_skill_not_in_cv_is_still_rejected():
    assert not is_skill_supported("Machine Learning", "Skills: Python, SQL")