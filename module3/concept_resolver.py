"""Map free-text skill names (from a CV or a job description) to concepts."""

import hashlib
import re
from pathlib import Path

import networkx as nx
import numpy as np

from module3.schemas import ConceptMatch

SEMANTIC_THRESHOLD = 0.80

_SEMANTIC_CACHE_KEY = "_semantic_label_embeddings"
_QUERY_CACHE_KEY = "_semantic_query_results"

# Label embeddings are saved here, so they are computed once, not on every start.
EMBEDDING_CACHE_DIR = Path(__file__).resolve().parent / "data" / ".cache"

def _normalize(text: str) -> str:
    text = re.sub(r"[^\w\s/+#.-]", " ", text.casefold())
    return re.sub(r"\s+", " ", text).strip()


_INDEX_KEY = "_label_index"
_PATTERNS_KEY = "_text_patterns"
MIN_TEXT_LABEL_LENGTH = 2


def _build_label_index(graph: nx.DiGraph) -> dict[str, tuple[str, str]]:
    """label -> (concept_id, 'exact' | 'alias'), cached on the graph."""

    cached = graph.graph.get(_INDEX_KEY)

    if cached is not None:
        return cached

    index: dict[str, tuple[str, str]] = {}

    for concept_id, attrs in graph.nodes(data=True):
        index[_normalize(attrs["concept"].name)] = (concept_id, "exact")

    for concept_id, attrs in graph.nodes(data=True):
        for alias in attrs["concept"].aliases:
            index.setdefault(_normalize(alias), (concept_id, "alias"))

    graph.graph[_INDEX_KEY] = index

    return index


def label_pattern(label: str) -> re.Pattern:
    """Whole-word pattern for a label, so 'R' does not match 'relevant'."""

    return re.compile(
        rf"(?<!\w){re.escape(_normalize(label))}(?!\w)",
        re.IGNORECASE,
    )


def concept_labels(graph: nx.DiGraph, concept_id: str) -> list[str]:
    """Name and aliases of a concept."""

    if concept_id not in graph:
        return []

    concept = graph.nodes[concept_id]["concept"]

    return [concept.name, *concept.aliases]


def find_concepts_in_text(graph: nx.DiGraph, text: str) -> set[str]:
    """Return the concept ids whose name or alias appears in the text."""

    if not isinstance(text, str) or not text.strip():
        return set()

    patterns = graph.graph.get(_PATTERNS_KEY)

    if patterns is None:
        patterns = [
            (concept_id, label_pattern(label))
            for label, (concept_id, _) in _build_label_index(graph).items()
            if len(label) >= MIN_TEXT_LABEL_LENGTH
        ]
        graph.graph[_PATTERNS_KEY] = patterns

    normalized = _normalize(text)

    return {cid for cid, pattern in patterns if pattern.search(normalized)}


def skill_key(
    graph: nx.DiGraph,
    skill: str,
) -> tuple[str, str | None]:
    """Comparison key and concept id. Two names for one concept share a key."""

    match = resolve_concept(graph, skill, use_semantic=True)

    if match.concept_id:
        return match.concept_id, match.concept_id

    return (_normalize(skill) if isinstance(skill, str) else ""), None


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
    """Semantic lookup, remembered per text: one skill is embedded only once."""

    results = graph.graph.setdefault(_QUERY_CACHE_KEY, {})
    key = _normalize(text)

    if key not in results:
        results[key] = _compute_semantic_match(graph, text)

    return results[key].model_copy(update={"query": text})


def _to_numpy(embeddings) -> np.ndarray:
    if hasattr(embeddings, "detach"):
        embeddings = embeddings.detach().cpu().numpy()
    return np.asarray(embeddings, dtype=np.float32)


def _label_embeddings(labels: list[str]) -> np.ndarray:
    """Embeddings for all labels, read from disk when the labels have not changed."""

    from module2.semantic_matcher import MODEL_NAME, encode_texts

    digest = hashlib.sha256("\n".join([MODEL_NAME, *labels]).encode("utf-8")).hexdigest()[:16]
    path = EMBEDDING_CACHE_DIR / f"label_embeddings_{digest}.npy"

    if path.is_file():
        try:
            embeddings = np.load(path)
            if embeddings.shape[0] == len(labels):
                return embeddings
        except (OSError, ValueError):
            pass

    embeddings = _to_numpy(encode_texts(labels))

    try:
        EMBEDDING_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(".tmp.npy")
        np.save(temp_path, embeddings)
        temp_path.replace(path)
    except OSError:
        pass

    return embeddings


def _compute_semantic_match(graph: nx.DiGraph, text: str) -> ConceptMatch:
    from module2.semantic_matcher import encode_texts

    cached = graph.graph.get(_SEMANTIC_CACHE_KEY)

    if cached is None:
        labels = []
        owners = []

        for concept_id, attrs in graph.nodes(data=True):
            concept = attrs["concept"]

            for label in [concept.name, *concept.aliases]:
                labels.append(label)
                owners.append(concept_id)

        cached = (owners, _label_embeddings(labels))
        graph.graph[_SEMANTIC_CACHE_KEY] = cached

    owners, label_embeddings = cached

    query_embedding = _to_numpy(encode_texts([text]))[0]

    similarities = (label_embeddings @ query_embedding).tolist()

    best = max(range(len(similarities)), key=similarities.__getitem__)
    score = float(similarities[best])

    if score < SEMANTIC_THRESHOLD:
        return ConceptMatch(
            query=text,
            score=max(0.0, min(score, 1.0)),
        )

    concept = graph.nodes[owners[best]]["concept"]

    return ConceptMatch(
        query=text,
        concept_id=owners[best],
        concept_name=concept.name,
        method="semantic",
        score=min(score, 1.0),
    )