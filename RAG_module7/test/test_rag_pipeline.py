from RAG_module7 import rag_pipeline
from RAG_module7.schemas import UserMemory, RAGResponse


def test_rag_pipeline_includes_user_memory(monkeypatch):
    memory = UserMemory(
        cv_id=14,
        target_career="Data Scientist",
        current_skills=["Python", "SQL"],
        knowledge_gaps=["Statistics"],
    )

    captured = {}

    monkeypatch.setattr(
        rag_pipeline,
        "retrieve_memory",
        lambda cv_id: memory,
    )
    monkeypatch.setattr(
        rag_pipeline,
        "get_latest_roadmap",
        lambda cv_id: None,
    )
    monkeypatch.setattr(
        rag_pipeline,
        "retrieve_documents",
        lambda question, target_career=None: [],
    )

    class FakeLLM:
        def invoke(self, prompt):
            captured["prompt"] = "\n".join(message.content for message in prompt)
            return type("Response", (), {"content": "Test answer"})()

    monkeypatch.setattr(rag_pipeline, "get_llm", lambda: FakeLLM())

    result = rag_pipeline.build_rag_context(
        14,
        "How can I learn statistics for Data Scientist?"
    )

    assert "Target career: Data Scientist" in captured["prompt"]
    assert "Python" in captured["prompt"]
    assert "SQL" in captured["prompt"]
    assert "Statistics" in captured["prompt"]
    assert result.answer == "Test answer"


def test_rag_pipeline_includes_roadmap(monkeypatch):
    captured = {}

    class FakeRoadmap:
        version = 2
        target_career = "Data Scientist"
        total_hours = 121
        total_weeks = 16

        def all_items(self):
            return []

    monkeypatch.setattr(
        rag_pipeline,
        "retrieve_memory",
        lambda cv_id: None,
    )
    monkeypatch.setattr(
        rag_pipeline,
        "get_latest_roadmap",
        lambda cv_id: FakeRoadmap(),
    )
    monkeypatch.setattr(
        rag_pipeline,
        "retrieve_documents",
        lambda question, target_career=None: [],
    )

    class FakeLLM:
        def invoke(self, prompt):
            captured["prompt"] = "\n".join(message.content for message in prompt)
            return type("Response", (), {"content": "Test answer"})()

    monkeypatch.setattr(rag_pipeline, "get_llm", lambda: FakeLLM())

    result = rag_pipeline.build_rag_context(
        14,
        "How can I improve my skills?"
    )

    assert "Roadmap version:" in captured["prompt"]
    assert "Total hours:" in captured["prompt"]
    assert "Total weeks:" in captured["prompt"]
    assert result.answer == "Test answer"


def test_rag_pipeline_returns_sources(monkeypatch):
    from RAG_module7.schemas import RetrievedDocument

    document = RetrievedDocument(
        title="Python Documentation",
        content="Python is a programming language.",
        source="Python",
    )

    monkeypatch.setattr(
        rag_pipeline,
        "retrieve_memory",
        lambda cv_id: None,
    )
    monkeypatch.setattr(
        rag_pipeline,
        "get_latest_roadmap",
        lambda cv_id: None,
    )
    monkeypatch.setattr(
        rag_pipeline,
        "retrieve_documents",
        lambda question, target_career=None: [document],
    )

    class FakeLLM:
        def invoke(self, prompt):
            return type("Response", (), {"content": "Test answer"})()

    monkeypatch.setattr(rag_pipeline, "get_llm", lambda: FakeLLM())

    result = rag_pipeline.build_rag_context(
        14,
        "How can I learn Python?"
    )

    assert isinstance(result.sources, list)
    assert len(result.sources) > 0