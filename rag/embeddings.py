"""
Embedding Model Module

Provides a singleton HuggingFace embedding model for generating
document and query embeddings locally (no API calls required).
"""

from langchain_huggingface import HuggingFaceEmbeddings

from utils.config import config
from utils.logger import get_logger

logger = get_logger(__name__)

# Module-level cache for the embedding model (singleton pattern)
_embedding_model: HuggingFaceEmbeddings = None


def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Get or create the HuggingFace embedding model.

    Uses a singleton pattern to avoid reloading the model on every call.
    The model runs locally — no API key required.

    Returns:
        HuggingFaceEmbeddings instance ready for use.
    """
    global _embedding_model

    if _embedding_model is not None:
        logger.debug("Reusing cached embedding model.")
        return _embedding_model

    model_name = config.embedding_model
    logger.info(f"Loading embedding model: {model_name}")

    try:
        _embedding_model = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        logger.info(f"Embedding model '{model_name}' loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load embedding model '{model_name}': {e}")
        raise RuntimeError(
            f"Failed to load embedding model '{model_name}'. "
            f"Ensure 'sentence-transformers' is installed. Error: {e}"
        ) from e

    return _embedding_model
