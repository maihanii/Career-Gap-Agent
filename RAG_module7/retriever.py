import hashlib
import logging
import re
from pathlib import Path
import numpy as np
from functools import lru_cache

from RAG_module7.knowledge_base import load_knowledge_base
from RAG_module7.schemas import RetrievedDocument

from module2.career_vector_store import load_all_career_embeddings
from module2.semantic_matcher import encode_texts

from module3.graph_store import get_graph
from module3.concept_resolver import find_concepts_in_text
from module3.knowledge_agent import get_root_cause_candidates

logger = logging.getLogger(__name__)

def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"\b\w+\b", text.casefold()))

@lru_cache(maxsize=1)
def _build_index_lookup():
    """Build the ESCO embedding index lookup once."""

    _, career_data = load_all_career_embeddings()
    lookup = {}

    for career_index, career in career_data.items():
        for category, field in career["categories"].items():
            for document, index in zip(
                field["documents"], field["indices"]
            ):
                lookup[index] = (
                    career_index,
                    career,
                    category,
                    document,
                )

    return lookup


KB_CACHE_DIR = Path(__file__).resolve().parent / "data" / ".cache"
# Same similarity range as career matching: below LOW is noise, above HIGH is a full match.
SEMANTIC_LOW = 0.45
SEMANTIC_HIGH = 0.75


KB_EMBED_CHARS = 100   # title + first 100 characters of content
KB_EMBED_CHUNK = 256   # documents per saved chunk


@lru_cache(maxsize=1)
def knowledge_base_embeddings() -> np.ndarray:
    """One embedding per knowledge base document, saved on disk until the documents change.

    Documents are embedded in chunks and each chunk is saved,
    so a stopped run continues where it stopped.
    """

    import shutil
    import time

    from module2.semantic_matcher import MODEL_NAME

    texts = [f"{d.title}. {d.content[:KB_EMBED_CHARS]}" for d in load_knowledge_base()]
    digest = hashlib.sha256("\n".join([MODEL_NAME, *texts]).encode("utf-8")).hexdigest()[:16]
    path = KB_CACHE_DIR / f"kb_embeddings_{digest}.npy"

    if path.is_file():
        try:
            embeddings = np.load(path)
            if embeddings.shape[0] == len(texts):
                return embeddings
        except (OSError, ValueError):
            pass

    parts_dir = KB_CACHE_DIR / f"parts_{digest}"
    parts_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    embedded_now = 0
    parts = []

    for start in range(0, len(texts), KB_EMBED_CHUNK):
        chunk = texts[start:start + KB_EMBED_CHUNK]
        part_path = parts_dir / f"{start:06d}.npy"

        if part_path.is_file():
            parts.append(np.load(part_path))
            continue

        part = encode_texts(chunk)
        if hasattr(part, "detach"):
            part = part.detach().float().cpu().numpy()
        part = np.asarray(part, dtype=np.float32)

        temp_path = parts_dir / f"{start:06d}.tmp.npy"
        np.save(temp_path, part)
        temp_path.replace(part_path)
        parts.append(part)

        embedded_now += len(chunk)
        finished = start + len(chunk)
        elapsed = time.time() - started
        minutes_left = (len(texts) - finished) / (embedded_now / elapsed) / 60
        print(
            f"KB embeddings: {finished}/{len(texts)} "
            f"({elapsed / 60:.1f} min so far, about {minutes_left:.0f} min left)",
            flush=True,
        )

    embeddings = np.vstack(parts)

    temp_path = path.with_suffix(".tmp.npy")
    np.save(temp_path, embeddings)
    temp_path.replace(path)
    shutil.rmtree(parts_dir, ignore_errors=True)

    return embeddings


def _semantic_scores(query: str):
    """0..1 per document by meaning, or None when the model is unavailable."""

    try:
        documents = knowledge_base_embeddings()
        vector = encode_texts([query])
        if hasattr(vector, "detach"):
            vector = vector.detach().float().cpu().numpy()
        vector = np.asarray(vector, dtype=np.float32)[0]
    except Exception:
        logger.warning("Semantic knowledge base search is unavailable.", exc_info=True)
        return None

    similarities = documents @ vector
    return np.clip((similarities - SEMANTIC_LOW) / (SEMANTIC_HIGH - SEMANTIC_LOW), 0.0, 1.0)


def _retrieve_learning_resources(query: str):
    stop_words = {
        "what", "how", "why", "when", "where",
        "is", "are", "the", "a", "an", "and",
        "or", "of", "to", "in", "for", "with",
        "do", "does", "i", "we", "you", "it",
        "between", "should", "can", "learn", "become", "job", "career",
        "about", "my", "me", "need", "next", "after", "before"
    }

    def normalize_words(text):
        words = _tokenize(text) - stop_words

        if "preprocessing" in words:
            words.add("preprocess")
        if "preprocess" in words:
            words.add("preprocessing")

        return words

    query_words = normalize_words(query)
    semantic = _semantic_scores(query)

    if not query_words and semantic is None:
        return []

    results = []

    for position, document in enumerate(load_knowledge_base()):
        title_words = normalize_words(document.title)
        content_words = normalize_words(document.content)
        skill_words = normalize_words(
            " ".join(document.metadata.get("skills", []))
        )

        score = 0.0

        if query_words:
            title_score = len(query_words & title_words) / len(query_words)
            skill_score = len(query_words & skill_words) / len(query_words)
            content_score = len(query_words & content_words) / len(query_words)

            score = (
                0.5 * title_score
                + 0.3 * skill_score
                + 0.2 * content_score
            )

        # Hybrid: the words match, or the meaning matches, whichever is stronger.
        if semantic is not None:
            score = max(score, float(semantic[position]))

        if score > 0:
            results.append((
                float(score),
                RetrievedDocument(
                    title=document.title,
                    content=document.content,
                    source=document.source,
                    metadata={
                        **document.metadata,
                        "type": "learning_resource",
                    },
                ),
            ))

    return sorted(results, key=lambda item: item[0], reverse=True)


def _matching_career_titles(target_career: str, titles: set[str]) -> set[str]:
    """ESCO titles that fit the user's target, e.g. 'Senior Data Analyst - Product' -> 'data analyst'.

    Exact match first, then the longest ESCO title found inside the target
    (or the target inside a title). Returns an empty set when nothing fits.
    """

    target = " ".join(_tokenize_ordered(target_career))

    if not target:
        return set()

    if target in titles:
        return {target}

    found = [
        title
        for title in titles
        if re.search(rf"(?<!\w){re.escape(title)}(?!\w)", target)
        or re.search(rf"(?<!\w){re.escape(target)}(?!\w)", title)
    ]

    if not found:
        return set()

    longest = max(len(title) for title in found)

    return {title for title in found if len(title) == longest}


def _tokenize_ordered(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", (text or "").casefold())


def _retrieve_career_knowledge(
    query: str,
    top_k: int,
    target_career: str | None,
):
    embeddings, career_data = load_all_career_embeddings()

    wanted_titles = set()

    if target_career:
        titles = {
            " ".join(_tokenize_ordered(career["career_title"]))
            for career in career_data.values()
        }
        wanted_titles = _matching_career_titles(target_career, titles)

    query_embedding = encode_texts([query])

    if query_embedding is None:
        return []

    query_vector = query_embedding.cpu().numpy()[0]

    candidate_indices = []

    for career in career_data.values():
        title = " ".join(_tokenize_ordered(career["career_title"]))

        # No matching ESCO title: search every career instead of returning nothing.
        if wanted_titles and title not in wanted_titles:
            continue

        for category, field in career["categories"].items():
            if category == "career_direction_keyword":
                continue

            candidate_indices.extend(field["indices"])

    if not candidate_indices:
        candidate_indices = list(range(len(embeddings)))

    candidate_indices = np.asarray(candidate_indices, dtype=np.int64)

    similarities = embeddings[candidate_indices] @ query_vector

    candidate_count = min(top_k * 10, len(candidate_indices))

    positions = np.argpartition(
        similarities, -candidate_count
    )[-candidate_count:]

    positions = positions[
        np.argsort(similarities[positions])[::-1]
    ]

    lookup = _build_index_lookup()
    results = []
    seen_documents = set()

    stop_words = {
    "how", "what", "why", "when", "where",
    "is", "are", "the", "a", "an", "and",
    "or", "of", "to", "in", "for", "with",
    "do", "does", "i", "we", "you", "it",
    "my", "me"
    }

    for position in positions:
        index = int(candidate_indices[position])
        score = float(similarities[position])

        if score < 0.45:
            continue

        career_index, career, category, content = lookup[index]

        query_terms = _tokenize(query) - stop_words
        content_terms = _tokenize(content) - stop_words

        if len(query_terms & content_terms) < 2:
            continue

        document_key = (career_index, content.casefold())

        if document_key in seen_documents:
            continue

        seen_documents.add(document_key)

        results.append((
            score,
            RetrievedDocument(
                title=career["career_title"],
                content=content,
                source="ESCO Career Knowledge Base",
                metadata={
                    "career_id": career["career_id"],
                    "career_index": career_index,
                    "category": category,
                    "type": "career_knowledge",
                },
            ),
        ))

    return results


def _retrieve_graph_knowledge(query: str):
    graph = get_graph()
    concept_ids = find_concepts_in_text(graph, query)

    results = []
    seen = set()

    for concept_id in sorted(concept_ids):
        candidates = get_root_cause_candidates(
            graph,
            concept_id,
            max_depth=3,
        )

        for candidate in candidates:
            if candidate.concept_id in seen:
                continue

            seen.add(candidate.concept_id)

            results.append(
                RetrievedDocument(
                    title=f"Prerequisite: {candidate.concept_name}",
                    content=(
                        f"{candidate.concept_name} is a possible prerequisite "
                        f"for {candidate.path_names[0]}. "
                        f"Learning path: {' -> '.join(candidate.path_names)}. "
                        "This is a graph-based hypothesis, not a confirmed "
                        "knowledge gap. Assessment evidence is required "
                        "to validate the user's knowledge level."
                    ),
                    source="Career Knowledge Graph",
                    metadata={
                        "type": "graph_prerequisite",
                        "concept_id": candidate.concept_id,
                        "source_concept_id": candidate.source_concept_id,
                        "depth": candidate.depth,
                        "path": candidate.path,
                        "path_names": candidate.path_names,
                    },
                )
            )

    return results


def retrieve_documents(
    query: str,
    top_k: int = 5,
    target_career: str | None = None,
) -> list[RetrievedDocument]:

    if not isinstance(query, str) or not query.strip() or top_k <= 0:
        return []

    resource_results = _retrieve_learning_resources(query)

    try:
        career_results = _retrieve_career_knowledge(
            query,
            top_k,
            target_career,
        )
    except Exception:
        logger.warning("Career knowledge is unavailable.", exc_info=True)
        career_results = []

    graph_results = _retrieve_graph_knowledge(query)

    
    has_graph = bool(graph_results)
    content_slots = top_k - int(has_graph)

    selected = resource_results[:min(3, content_slots)]

    remaining = content_slots - len(selected)
    selected += career_results[:min(1, remaining)]

    remaining = content_slots - len(selected)
    selected += career_results[1:1 + remaining]

    remaining = content_slots - len(selected)
    selected += resource_results[3:3 + remaining]

    if has_graph:
        selected.append((0.0, graph_results[0]))

    return [document for _, document in selected]