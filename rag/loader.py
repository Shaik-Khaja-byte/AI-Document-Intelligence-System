"""
PDF Document Loader Module

Handles loading and extracting text from PDF documents
using LangChain's PyPDFLoader.
"""

from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from utils.logger import get_logger

logger = get_logger(__name__)


def load_pdf(file_path: str) -> List[Document]:
    """
    Load a PDF file and extract text content page by page.

    Args:
        file_path: Path to the PDF file.

    Returns:
        List of Document objects, one per page.

    Raises:
        FileNotFoundError: If the PDF file doesn't exist.
        ValueError: If the PDF contains no extractable text.
    """
    path = Path(file_path)

    if not path.exists():
        logger.error(f"PDF file not found: {file_path}")
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    if not path.suffix.lower() == ".pdf":
        logger.error(f"File is not a PDF: {file_path}")
        raise ValueError(f"Expected a .pdf file, got: {path.suffix}")

    logger.info(f"Loading PDF: {path.name}")

    try:
        loader = PyPDFLoader(str(path))
        documents = loader.load()
    except Exception as e:
        logger.error(f"Failed to load PDF '{path.name}': {e}")
        raise RuntimeError(f"Failed to load PDF: {e}") from e

    if not documents:
        logger.warning(f"PDF '{path.name}' contains no extractable text.")
        raise ValueError(f"PDF '{path.name}' contains no extractable text.")

    # Filter out pages with no meaningful content
    valid_docs = [doc for doc in documents if doc.page_content.strip()]

    if not valid_docs:
        logger.warning(f"PDF '{path.name}' has pages but no readable text content.")
        raise ValueError(f"PDF '{path.name}' has pages but no readable text content.")

    logger.info(
        f"Successfully loaded {len(valid_docs)} page(s) from '{path.name}' "
        f"({sum(len(d.page_content) for d in valid_docs):,} characters total)"
    )

    return valid_docs


def load_pdf_from_bytes(file_bytes: bytes, file_name: str = "uploaded.pdf") -> List[Document]:
    """
    Load a PDF from raw bytes (e.g., from Streamlit file uploader).

    Args:
        file_bytes: Raw bytes of the PDF file.
        file_name: Original filename for metadata.

    Returns:
        List of Document objects.
    """
    import tempfile
    import os

    if not file_bytes:
        raise ValueError("Received empty file bytes.")

    logger.info(f"Loading PDF from bytes: {file_name} ({len(file_bytes):,} bytes)")

    # Write bytes to a temporary file and load with PyPDFLoader
    tmp_dir = tempfile.mkdtemp()
    tmp_path = os.path.join(tmp_dir, file_name)

    try:
        with open(tmp_path, "wb") as f:
            f.write(file_bytes)

        documents = load_pdf(tmp_path)

        # Update metadata to reflect original filename
        for doc in documents:
            doc.metadata["source"] = file_name

        return documents

    finally:
        # Cleanup temp file
        try:
            os.remove(tmp_path)
            os.rmdir(tmp_dir)
        except OSError:
            pass
