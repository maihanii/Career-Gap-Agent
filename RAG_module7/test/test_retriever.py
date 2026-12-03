import pytest

from RAG_module7.retriever import retrieve_documents

pytestmark = pytest.mark.integration


def test_retriever_returns_learning_resources():
    results = retrieve_documents("Python", target_career="Data Scientist")

    assert results
    assert any(
        doc.metadata.get("type") == "learning_resource"
        for doc in results
    )


def test_retriever_respects_target_career():
    results = retrieve_documents(
        "statistics",
        target_career="Data Scientist",
    )

    career_results = [
        doc for doc in results
        if doc.metadata.get("type") == "career_knowledge"
    ]

    assert all(
        doc.title.casefold() == "data scientist"
        for doc in career_results
    )


def test_retriever_returns_graph_knowledge():
    results = retrieve_documents(
        "Machine Learning",
        target_career="Data Scientist",
    )

    assert any(
        doc.metadata.get("type") == "graph_prerequisite"
        for doc in results
    )


def test_retriever_rejects_invalid_queries():
    assert retrieve_documents("") == []
    assert retrieve_documents("Python", top_k=0) == []