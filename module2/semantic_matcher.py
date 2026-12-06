"""Semantic embedding utilities for career matching."""

import re
import torch
from functools import lru_cache
from sentence_transformers import SentenceTransformer

MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"

@lru_cache(maxsize=1)
def get_model():
    """Load the embedding model once and reuse it."""
    return SentenceTransformer(MODEL_NAME, model_kwargs={"dtype": torch.float32})


def split_into_sentences(text: str) -> list[str]:
    """Split text into meaningful sentences."""
    if not text:
        return []

    sentences = re.split(r'(?<=[.!?])\s+|[\n\r]+', text)
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def encode_texts(texts: list[str]):
    """Encode texts and return normalized float32 embeddings."""
    if not texts:
        return None

    embeddings = get_model().encode(
        texts,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=16,
    )

    return torch.nn.functional.normalize(embeddings.float(), p=2, dim=1)