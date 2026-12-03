"""Persistent ChromaDB access for Career Discovery embeddings."""

import logging
from functools import lru_cache
from pathlib import Path

import chromadb
import numpy as np

from module2.semantic_matcher import MODEL_NAME
from module2.requirement_filter import is_academic_research_requirement

logger = logging.getLogger(__name__)


BASE_DIR = Path(__file__).resolve().parent
CHROMA_PATH = BASE_DIR / "chroma_db_rebuilt"
COLLECTION_NAME = "career_discovery"


def get_career_collection():
    """Access the existing career embeddings collection."""

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = client.get_collection(name=COLLECTION_NAME)

    if collection.metadata.get("embedding_model") != MODEL_NAME:
        raise ValueError(
            "The career collection uses a different embedding model."
        )

    return collection


@lru_cache(maxsize=1)
def load_all_career_embeddings():
    """Load and cache all career embeddings and their metadata indexes."""

    collection = get_career_collection()
    total_count = collection.count()

    if total_count == 0:
        raise ValueError("Career embeddings collection is empty.")

    batch_size = 1000
    offset = 0
    all_embeddings = None
    career_data = {}

    while offset < total_count:
        result = collection.get(
            limit=batch_size,
            offset=offset,
            include=["embeddings", "documents", "metadatas"],
        )

        batch_ids = result["ids"]

        if not batch_ids:
            break

        batch_embeddings = np.asarray(
            result["embeddings"],
            dtype=np.float32,
        )

        if batch_embeddings.ndim != 2:
            raise RuntimeError("Invalid career embedding dimensions.")

        if len(batch_embeddings) != len(batch_ids):
            raise RuntimeError("Embedding count does not match IDs.")

        if all_embeddings is None:
            all_embeddings = np.empty(
                (total_count, batch_embeddings.shape[1]),
                dtype=np.float32,
            )

        if batch_embeddings.shape[1] != all_embeddings.shape[1]:
            raise RuntimeError("Inconsistent embedding dimensions.")

        batch_length = len(batch_ids)
        all_embeddings[offset:offset + batch_length] = batch_embeddings

        for index, metadata in enumerate(result["metadatas"]):
            career_index = int(metadata["career_index"])
            category = metadata["category"]

            career_entry = career_data.setdefault(
                career_index,
                {
                    "career_title": metadata["career_title"],
                    "career_id": metadata["career_id"],
                    "categories": {},
                },
            )

            field_data = career_entry["categories"].setdefault(
                category,
                {"documents": [], "indices": []},
            )

            field_data["documents"].append(
                result["documents"][index]
            )
            field_data["indices"].append(offset + index)

        offset += batch_length
        logger.debug("Loaded %d / %d embeddings.", offset, total_count)

    if all_embeddings is None or offset != total_count:
        raise RuntimeError(
            f"Incomplete embedding load: {offset} / {total_count}."
        )

    logger.info(
        "Loaded %d career embeddings with dimension %d.",
        total_count,
        all_embeddings.shape[1],
    )

    return all_embeddings, career_data


def get_career_field_embeddings(career_index: int, category: str):
    """Get filtered precomputed embeddings for a specific career field."""

    all_embeddings, career_data = load_all_career_embeddings()

    career = career_data.get(career_index)
    if career is None:
        return [], None

    field_data = career["categories"].get(category)

    if field_data is None:
        return [], None

    documents = field_data["documents"]
    indices = field_data["indices"]

    filtered_documents = []
    filtered_indices = []

    for document, index in zip(documents, indices):
        if is_academic_research_requirement(document):
            continue

        filtered_documents.append(document)
        filtered_indices.append(index)

    if not filtered_indices:
        return [], None

    return filtered_documents, all_embeddings[filtered_indices]