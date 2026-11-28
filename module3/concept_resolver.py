"""Map free-text skill names (from a CV or a job description) to concepts."""

import re

import networkx as nx

from module3.schemas import ConceptMatch

SEMANTIC_THRESHOLD = 0.80


def _normalize(text: str) -> str:
    text = re.sub(r"[^\w\s/+#.-]", " ", text.casefold())
    return re.sub(r"\s+", " ", text).strip()


def _build_label_index(graph: nx.DiGraph) -> dict[str, tuple[str, str]]:
    """label -> (concept_id, 'exact' | 'alias')."""

    index: dict[str, tuple[str, str]] = {}

    for concept_id, attrs in graph.nodes(data=True):
        concept = attrs["concept"]
        index[_normalize(concept.name)] = (concept_id, "exact")

    for concept_id, attrs in graph.nodes(data=True):
        concept = attrs["concept"]

        for alias in concept.aliases:
            index.setdefault(_normalize(alias), (concept_id, "alias"))

    return index


def resolve_concept(
    graph: nx.DiGraph,
    text: str,
    use_semantic: bool = False,
) -> ConceptMatch:
    """Resolve one skill name to a concept.

    Exact name and alias matching come first. The semantic fallback is
    optional because it loads the embedding model from module2.
    """

    if not isinstance(text, str) or not text.strip():
        return ConceptMatch(query=text if isinstance(text, str) else "")

    index = _build_label_index(graph)
    key = _normalize(text)

    if key in index:
        concept_id, method = index[key]
        concept = graph.nodes[concept_id]["concept"]

        return ConceptMatch(
            query=text,
            concept_id=concept_id,
            concept_name=concept.name,
            method=method,
            score=1.0,
        )

    if not use_semantic:
        return ConceptMatch(query=text)

    return _semantic_match(graph, text)


def _semantic_match(graph: nx.DiGraph, text: str) -> ConceptMatch:
    from module2.semantic_matcher import encode_texts

    labels = []
    owners = []

    for concept_id, attrs in graph.nodes(data=True):
        concept = attrs["concept"]

        for label in [concept.name, *concept.aliases]:
            labels.append(label)
            owners.append(concept_id)

    embeddings = encode_texts([text] + labels)
    similarities = (embeddings[1:] @ embeddings[0]).tolist()

    best = max(range(len(similarities)), key=similarities.__getitem__)
    score = float(similarities[best])

    if score < SEMANTIC_THRESHOLD:
        return ConceptMatch(query=text, score=max(0.0, min(score, 1.0)))

    concept = graph.nodes[owners[best]]["concept"]

    return ConceptMatch(
        query=text,
        concept_id=owners[best],
        concept_name=concept.name,
        method="semantic",
        score=min(score, 1.0),
    )


def resolve_concepts(
    graph: nx.DiGraph,
    texts: list[str],
    use_semantic: bool = False,
) -> list[ConceptMatch]:
    return [resolve_concept(graph, text, use_semantic) for text in texts]