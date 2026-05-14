"""
embeddings.py — Build or load cached sentence-transformer embeddings.
"""
import numpy as np
from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL, EXPECTED_DIM, EMBED_CACHE, TEXT_CACHE


_embedder: SentenceTransformer = None


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder


def get_or_build_embeddings(texts: np.ndarray) -> np.ndarray:
    """Return (N, 768) embedding array for `texts`, using disk cache when valid."""
    embedder = get_embedder()
    cache_valid = False

    if EMBED_CACHE and TEXT_CACHE:
        import os
        if os.path.exists(EMBED_CACHE) and os.path.exists(TEXT_CACHE):
            ct        = np.load(TEXT_CACHE, allow_pickle=True)
            emb_check = np.load(EMBED_CACHE, mmap_mode="r")
            cache_valid = (
                len(ct) == len(texts)
                and np.array_equal(ct, texts)
                and emb_check.shape[1] == EXPECTED_DIM
            )

    if cache_valid:
        print("Loading cached embeddings…")
        return np.load(EMBED_CACHE)

    print(f"Encoding {len(texts):,} texts with {EMBEDDING_MODEL}…")
    embeddings = embedder.encode(texts.tolist(), batch_size=64, show_progress_bar=True)
    np.save(EMBED_CACHE, embeddings)
    np.save(TEXT_CACHE, texts)
    print("Embeddings cached to disk.")
    assert embeddings.shape[1] == EXPECTED_DIM
    return embeddings


def encode_single(text: str) -> np.ndarray:
    """Return (1, 768) embedding for a single string."""
    return get_embedder().encode([text])