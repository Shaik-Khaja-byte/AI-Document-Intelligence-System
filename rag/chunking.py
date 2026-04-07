"""
Text Chunking Module

Splits documents into smaller, overlapping chunks for embedding
using LangChain's RecursiveCharacterTextSplitter.
"""

from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from utils.config import config
from utils.logger import get_logger

logger = get_logger(__name__)


def chunk_documents(
    documents: List[Document],
    chunk_size: int = None,
    chunk_overlap: int = None,
) -> List[Document]:
    """
    Split documents into smaller chunks with overlap for better retrieval.

    Args:
        documents: List of Document objects to split.
        chunk_size: Maximum size of each chunk in characters.
                    Defaults to config.chunk_size.
        chunk_overlap: Number of overlapping characters between chunks.
                       Defaults to config.chunk_overlap.

    Returns:
        List of chunked Document objects.

    Raises:
        ValueError: If documents list is empty or parameters are invalid.
    """
    chunk_size = chunk_size or config.chunk_size
    chunk_overlap = chunk_overlap or config.chunk_overlap

    if not documents:
        logger.error("Received empty documents list for chunking.")
        raise ValueError("Cannot chunk an empty list of documents.")

    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be less than chunk_size ({chunk_size})"
        )

    logger.info(
        f"Chunking {len(documents)} document(s) "
        f"(chunk_size={chunk_size}, overlap={chunk_overlap})"
    )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
        is_separator_regex=False,
    )

    chunks = text_splitter.split_documents(documents)

    if not chunks:
        logger.warning("Chunking produced zero chunks — document content may be too short.")
        return documents  # Return original docs if chunking produces nothing

    logger.info(
        f"Created {len(chunks)} chunk(s) from {len(documents)} document(s) "
        f"(avg {sum(len(c.page_content) for c in chunks) // len(chunks)} chars/chunk)"
    )

    return chunks
