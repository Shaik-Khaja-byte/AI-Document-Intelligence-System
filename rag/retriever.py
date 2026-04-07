"""
Vector Store & Retrieval Module

Handles FAISS vector store creation, persistence, and similarity search
for retrieving relevant document chunks. Supports hash-based caching
to avoid recomputing embeddings for previously processed documents.
"""

import hashlib
import os
from pathlib import Path
from typing import List, Dict, Any, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from utils.config import config
from utils.logger import get_logger

logger = get_logger(__name__)


# ── Document Hashing ─────────────────────────────────────────────────


def compute_document_hash(file_bytes: bytes) -> str:
    """
    Compute a stable MD5 hash of a document's raw bytes.

    Used as a cache key so we can detect when a user re-uploads
    the same PDF and skip re-processing entirely.

    Args:
        file_bytes: Raw bytes of the document file.

    Returns:
        Hex-digest string (32 characters).
    """
    return hashlib.md5(file_bytes).hexdigest()


def _cache_path(doc_hash: str) -> Path:
    """Return the FAISS cache directory for a given document hash."""
    return Path(config.faiss_cache_dir) / doc_hash


def has_cached_index(doc_hash: str) -> bool:
    """
    Check whether a persistent FAISS index already exists for a document.

    Args:
        doc_hash: MD5 hash of the document bytes.

    Returns:
        True if a cached index directory exists with the required files.
    """
    cache_dir = _cache_path(doc_hash)
    # FAISS save_local creates 'index.faiss' and 'index.pkl'
    return (
        cache_dir.exists()
        and (cache_dir / "index.faiss").exists()
        and (cache_dir / "index.pkl").exists()
    )


# ── Vector Store Creation ────────────────────────────────────────────


def create_vector_store(
    chunks: List[Document],
    embeddings: HuggingFaceEmbeddings,
) -> FAISS:
    """
    Create a FAISS vector store from document chunks.

    Args:
        chunks: List of Document chunks to embed and index.
        embeddings: Embedding model to generate vectors.

    Returns:
        FAISS vector store instance.

    Raises:
        ValueError: If chunks list is empty.
        RuntimeError: If FAISS index creation fails.
    """
    if not chunks:
        logger.error("Cannot create vector store from empty chunks list.")
        raise ValueError("Cannot create vector store from empty chunks list.")

    logger.info(f"Creating FAISS vector store from {len(chunks)} chunk(s)...")

    try:
        vector_store = FAISS.from_documents(
            documents=chunks,
            embedding=embeddings,
        )
        logger.info(f"FAISS vector store created successfully with {len(chunks)} vectors.")
        return vector_store

    except Exception as e:
        logger.error(f"Failed to create FAISS vector store: {e}")
        raise RuntimeError(f"Failed to create FAISS vector store: {e}") from e


# ── Retrieval ────────────────────────────────────────────────────────


def retrieve_relevant_chunks(
    vector_store: FAISS,
    query: str,
    k: int = None,
) -> List[Dict[str, Any]]:
    """
    Retrieve the most relevant document chunks for a given query.

    Args:
        vector_store: FAISS vector store to search.
        query: User's search query.
        k: Number of top results to return. Defaults to config.top_k.

    Returns:
        List of dicts with keys: 'content', 'metadata', 'score'.
    """
    k = k or config.top_k

    if not query.strip():
        logger.warning("Empty query received for retrieval.")
        return []

    logger.info(f"Retrieving top-{k} chunks for query: '{query[:80]}...'")

    try:
        # similarity_search_with_score returns (Document, score) tuples
        results = vector_store.similarity_search_with_score(query, k=k)

        structured_results = []
        for doc, score in results:
            structured_results.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": round(float(score), 4),
            })

        logger.info(
            f"Retrieved {len(structured_results)} chunk(s). "
            f"Best score: {structured_results[0]['score'] if structured_results else 'N/A'}"
        )

        return structured_results

    except Exception as e:
        logger.error(f"Retrieval failed: {e}")
        raise RuntimeError(f"Retrieval failed: {e}") from e


# ── Persistence (Hash-Based) ────────────────────────────────────────


def save_vector_store(
    vector_store: FAISS,
    doc_hash: str = None,
    path: str = None,
) -> str:
    """
    Save the FAISS vector store to disk.

    If doc_hash is provided, saves to the hash-based cache directory.
    Otherwise falls back to the provided path or config default.

    Args:
        vector_store: FAISS vector store to persist.
        doc_hash: Optional document hash for cache key.
        path: Optional explicit save path (overrides doc_hash).

    Returns:
        The path where the index was saved.
    """
    if path:
        save_path = path
    elif doc_hash:
        save_path = str(_cache_path(doc_hash))
    else:
        save_path = config.faiss_index_dir

    # Ensure directory exists
    os.makedirs(save_path, exist_ok=True)

    logger.info(f"Saving FAISS index to: {save_path}")
    vector_store.save_local(save_path)
    logger.info("FAISS index saved successfully.")
    return save_path


def load_vector_store(
    embeddings: HuggingFaceEmbeddings,
    doc_hash: str = None,
    path: str = None,
) -> Optional[FAISS]:
    """
    Load a FAISS vector store from disk.

    If doc_hash is provided, loads from the hash-based cache directory.
    Otherwise falls back to the provided path or config default.

    Args:
        embeddings: Embedding model (needed for deserialization).
        doc_hash: Optional document hash for cache lookup.
        path: Optional explicit load path (overrides doc_hash).

    Returns:
        FAISS vector store instance, or None if the cache doesn't exist.
    """
    if path:
        load_path = path
    elif doc_hash:
        load_path = str(_cache_path(doc_hash))
    else:
        load_path = config.faiss_index_dir

    if not Path(load_path).exists():
        logger.warning(f"FAISS index not found at: {load_path}")
        return None

    logger.info(f"Loading FAISS index from: {load_path}")

    try:
        vector_store = FAISS.load_local(
            load_path, embeddings, allow_dangerous_deserialization=True
        )
        logger.info("FAISS index loaded successfully.")
        return vector_store

    except Exception as e:
        logger.error(f"Failed to load FAISS index from '{load_path}': {e}")
        return None
