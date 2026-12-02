from app.main import public
from module5.schemas import Question


def test_public_question_does_not_expose_answer_key():
    question = Question(
        question_id="q1",
        concept_id="python-basics",
        text="What is Python?",
        options=["Language", "Database"],
        correct_index=0,
        explanation="Python is a programming language.",
        difficulty=1,
    )

    result = public(question)

    assert result is not None
    assert result.question_id == "q1"
    assert result.concept_id == "python-basics"
    assert result.text == "What is Python?"
    assert result.options == ["Language", "Database"]

    data = result.model_dump()
    assert "correct_index" not in data
    assert "explanation" not in data
    assert "difficulty" not in data


def test_public_question_returns_none_for_none():
    assert public(None) is None
