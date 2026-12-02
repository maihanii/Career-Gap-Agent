from RAG_module7.rag_pipeline import build_rag_context


def test_rag_pipeline_includes_user_memory():
    result = build_rag_context(
        14,
        "How can I learn statistics for Data Scientist?"
    )

    assert "Target career: Data Scientist" in result.answer
    assert "Python" in result.answer
    assert "SQL" in result.answer
    assert "Statistics" in result.answer


def test_rag_pipeline_includes_roadmap():
    result = build_rag_context(
        14,
        "How can I improve my skills?"
    )

    assert "Roadmap version:" in result.answer
    assert "Total hours:" in result.answer
    assert "Total weeks:" in result.answer


def test_rag_pipeline_returns_sources():
    result = build_rag_context(
        14,
        "How can I learn Python?"
    )

    assert isinstance(result.sources, list)
    assert len(result.sources) > 0
