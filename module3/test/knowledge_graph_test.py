import pytest

from module3.graph_store import (
    build_graph,
    get_graph,
    load_graph_data,
    validate_graph_data,
)
from module3.concept_resolver import resolve_concept
from module3.knowledge_agent import (
    filter_unmet,
    get_all_prerequisites,
    get_dependents,
    get_direct_prerequisites,
    get_learning_order,
    get_root_cause_candidates,
)
from module3.schemas import Concept, KnowledgeGraphData, Prerequisite


def make_data(edges, ids=("a", "b", "c")):
    return KnowledgeGraphData(
        concepts=[Concept(concept_id=i, name=i.upper()) for i in ids],
        prerequisites=[Prerequisite(concept_id=a, requires_id=b) for a, b in edges],
    )


def test_seed_graph_is_valid():
    data = load_graph_data()
    validate_graph_data(data)
    assert len(data.concepts) > 20


def test_cycle_is_rejected():
    with pytest.raises(ValueError, match="cycle"):
        validate_graph_data(make_data([("a", "b"), ("b", "a")]))


def test_unknown_concept_in_edge_is_rejected():
    with pytest.raises(ValueError, match="Unknown"):
        validate_graph_data(make_data([("a", "zzz")]))


def test_duplicate_alias_is_rejected():
    data = KnowledgeGraphData(
        concepts=[
            Concept(concept_id="a", name="A", aliases=["shared"]),
            Concept(concept_id="b", name="B", aliases=["Shared"]),
        ]
    )
    with pytest.raises(ValueError, match="used by both"):
        validate_graph_data(data)


def test_ab_testing_root_cause_chain():
    graph = get_graph()
    candidates = get_root_cause_candidates(graph, "ab_testing")
    by_id = {c.concept_id: c for c in candidates}

    assert by_id["hypothesis_testing"].depth == 1
    assert by_id["statistics"].depth == 3
    assert "basic_probability" in by_id
    assert by_id["statistics"].path[0] == "ab_testing"
    assert by_id["statistics"].path[-1] == "statistics"
    assert [c.depth for c in candidates] == sorted(c.depth for c in candidates)


def test_max_depth_limits_candidates():
    graph = get_graph()
    candidates = get_root_cause_candidates(graph, "ab_testing", max_depth=1)
    assert {c.concept_id for c in candidates} == {
        "hypothesis_testing",
        "experiment_design",
    }


def test_invalid_max_depth_and_unknown_concept():
    graph = get_graph()
    with pytest.raises(ValueError):
        get_root_cause_candidates(graph, "ab_testing", max_depth=0)
    with pytest.raises(ValueError):
        get_root_cause_candidates(graph, "not_a_concept")


def test_prerequisites_and_dependents():
    graph = get_graph()
    assert "basic_probability" in get_all_prerequisites(graph, "statistics")
    assert get_direct_prerequisites(graph, "numpy") == ["python"]
    assert "ab_testing" in get_dependents(graph, "probability")


def test_learning_order_puts_prerequisites_first():
    graph = get_graph()
    order = get_learning_order(graph, ["ab_testing"])
    position = {concept: i for i, concept in enumerate(order)}

    assert order[-1] == "ab_testing"
    for edge_from, edge_to in graph.subgraph(order).edges:
        assert position[edge_to] < position[edge_from]


def test_filter_unmet_keeps_order():
    graph = get_graph()
    order = get_learning_order(graph, ["ab_testing"])
    remaining = filter_unmet(graph, order, {"basic_probability"})
    assert "basic_probability" not in remaining
    assert remaining == [c for c in order if c != "basic_probability"]


def test_resolve_exact_and_alias():
    graph = get_graph()

    exact = resolve_concept(graph, "A/B Testing")
    assert exact.concept_id == "ab_testing" and exact.method == "exact"

    alias = resolve_concept(graph, "split testing")
    assert alias.concept_id == "ab_testing" and alias.method == "alias"

    python = resolve_concept(graph, "Python Programming")
    assert python.concept_id == "python"


def test_resolve_unknown_without_semantic():
    graph = get_graph()
    result = resolve_concept(graph, "underwater basket weaving")
    assert result.concept_id is None and result.method == "none"
    assert resolve_concept(graph, "   ").concept_id is None


@pytest.mark.integration
def test_resolve_unknown_with_semantic():
    graph = get_graph()

    result = resolve_concept(
        graph,
        "Predictive Modeling",
        use_semantic=True,
    )

    assert result.concept_id is None
    assert result.method == "none"
    assert result.score < 0.80


@pytest.mark.integration
def test_resolve_semantic_match():
    graph = get_graph()

    result = resolve_concept(
        graph,
        "neural network models",
        use_semantic=True,
    )

    assert result.concept_id == "neural_networks"
    assert result.method == "semantic"
    assert result.score >= 0.80


@pytest.mark.integration
def test_semantic_embeddings_are_cached():
    graph = get_graph()

    resolve_concept(
        graph,
        "neural network models",
        use_semantic=True,
    )

    assert "_semantic_label_embeddings" in graph.graph

    owners, embeddings = graph.graph["_semantic_label_embeddings"]

    assert len(owners) == embeddings.shape[0]
    assert embeddings.shape[1] == 1024


def test_exact_match_does_not_need_semantic():
    graph = get_graph()

    result = resolve_concept(
        graph,
        "Python",
        use_semantic=True,
    )

    assert result.concept_id == "python"
    assert result.method == "exact"