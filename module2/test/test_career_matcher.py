"""Career matcher rules, tested without ChromaDB or the embedding model."""

import numpy as np

import module2.career_matcher as cm
from module2.schemas import CareerSchema, UserSkills

STORE = {
    "required_skill": ["normalise data", "interpret current data"],
    "required_knowledge": ["Python (computer programming)", "statistics", "ML (computer programming)"],
}


def fake_store(career_index, category):
    docs = STORE.get(category, [])
    return docs, (np.eye(len(docs), 8, dtype=np.float32) if docs else None)


def match(skills, monkeypatch):
    monkeypatch.setattr(cm, "get_aligned_career_vectors", fake_store)
    monkeypatch.setattr(cm, "encode_texts", lambda texts: None)  # no semantic matching
    user = UserSkills(skills=skills)
    career = CareerSchema(career_id="ds", title="data scientist",
                          required_skills=STORE["required_skill"])
    return cm.calculate_match(user, career, 0, cm.prepare_user_embeddings(user))


def test_esco_short_name():
    assert cm.esco_short_name("Python (computer programming)") == "Python"
    assert cm.esco_short_name("ML (computer programming)") is None  # a language, not ML
    assert cm.esco_short_name("statistics") is None


def test_cv_skills_count_as_esco_knowledge(monkeypatch):
    result = match(["Python", "Statistics"], monkeypatch)
    assert result.knowledge_score > 60  # 2 of 3 knowledge items


def test_ml_does_not_match_the_ml_language(monkeypatch):
    result = match(["ML"], monkeypatch)
    assert result.knowledge_score == 0


def test_missing_experience_is_not_scored_as_zero(monkeypatch):
    result = match(["Python"], monkeypatch)
    assert result.experience_score is None