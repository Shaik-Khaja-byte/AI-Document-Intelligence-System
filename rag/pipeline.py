"""
RAG Pipeline Module

Orchestrates the full Retrieval-Augmented Generation pipeline:
PDF loading → chunking → embedding → FAISS indexing → retrieval → LLM generation.

Supports:
- Hash-based FAISS caching (skip re-processing for same document)
- Conversational memory (chat history passed to LLM)
- Intelligent query routing (RAG vs. General)
"""

from typing import List, Dict, Any, Optional

from langchain_community.vectorstores import FAISS

from rag.loader import load_pdf, load_pdf_from_bytes
from rag.chunking import chunk_documents
from rag.embeddings import get_embedding_model
from rag.retriever import (
    create_vector_store,
    retrieve_relevant_chunks,
    save_vector_store,
    load_vector_store,
    compute_document_hash,
    has_cached_index,
)
from llm.groq_client import GroqClient
from agents.router import QueryRouter
from utils.config import config
from utils.logger import get_logger

logger = get_logger(__name__)


class RAGPipeline:
    """
    Full RAG pipeline orchestrator.

    Manages the lifecycle of document ingestion, indexing, and
    query-answering with intelligent routing and chat memory.
    """

    def __init__(self):
        """Initialize the RAG pipeline components."""
        logger.info("Initializing RAG Pipeline...")

        # Validate config before proceeding
        config.validate()

        # Initialize components
        self.embeddings = get_embedding_model()
        self.llm_client = GroqClient()
        self.router = QueryRouter(llm_client=self.llm_client)

        # State
        self.vector_store: Optional[FAISS] = None
        self.is_document_loaded: bool = False
        self.document_name: str = ""
        self.document_hash: str = ""
        self.chunk_count: int = 0

        logger.info("RAG Pipeline initialized successfully.")

    # ── Document Ingestion ───────────────────────────────────────

    def ingest_pdf(self, file_path: str) -> Dict[str, Any]:
        """
        Ingest a PDF file: load → chunk → embed → index.

        Args:
            file_path: Path to the PDF file.

        Returns:
            Dict with ingestion stats (pages, chunks, status).
        """
        logger.info(f"Starting PDF ingestion: {file_path}")

        try:
            # Read file bytes for hashing
            with open(file_path, "rb") as f:
                file_bytes = f.read()

            doc_hash = compute_document_hash(file_bytes)
            doc_name = file_path.split("/")[-1].split("\\")[-1]

            # Check for cached FAISS index
            if has_cached_index(doc_hash):
                return self._load_from_cache(doc_hash, doc_name)

            # Step 1: Load PDF
            documents = load_pdf(file_path)

            # Step 2: Chunk documents
            chunks = chunk_documents(documents)

            # Step 3: Create and cache vector store
            self.vector_store = create_vector_store(chunks, self.embeddings)
            save_vector_store(self.vector_store, doc_hash=doc_hash)

            # Update state
            self._update_state(doc_name, doc_hash, len(chunks))

            result = {
                "status": "success",
                "cached": False,
                "document": doc_name,
                "pages": len(documents),
                "chunks": len(chunks),
                "message": f"Successfully ingested '{doc_name}' — "
                           f"{len(documents)} pages, {len(chunks)} chunks indexed.",
            }
            logger.info(result["message"])
            return result

        except Exception as e:
            logger.error(f"PDF ingestion failed: {e}")
            return {
                "status": "error",
                "cached": False,
                "document": file_path,
                "message": f"Ingestion failed: {str(e)}",
            }

    def ingest_pdf_bytes(self, file_bytes: bytes, file_name: str) -> Dict[str, Any]:
        """
        Ingest a PDF from raw bytes (e.g., Streamlit upload).

        If the document has been processed before (same MD5 hash),
        the cached FAISS index is loaded instead of recomputing.

        Args:
            file_bytes: Raw PDF bytes.
            file_name: Original filename.

        Returns:
            Dict with ingestion stats.
        """
        logger.info(f"Starting PDF ingestion from bytes: {file_name}")

        try:
            # Compute hash to check cache
            doc_hash = compute_document_hash(file_bytes)
            logger.info(f"Document hash: {doc_hash}")

            # Check for cached FAISS index
            if has_cached_index(doc_hash):
                return self._load_from_cache(doc_hash, file_name)

            # Step 1: Load PDF from bytes
            documents = load_pdf_from_bytes(file_bytes, file_name)

            # Step 2: Chunk documents
            chunks = chunk_documents(documents)

            # Step 3: Create and cache vector store
            self.vector_store = create_vector_store(chunks, self.embeddings)
            save_vector_store(self.vector_store, doc_hash=doc_hash)

            # Update state
            self._update_state(file_name, doc_hash, len(chunks))

            result = {
                "status": "success",
                "cached": False,
                "document": file_name,
                "pages": len(documents),
                "chunks": len(chunks),
                "message": f"Successfully ingested '{file_name}' — "
                           f"{len(documents)} pages, {len(chunks)} chunks indexed.",
            }
            logger.info(result["message"])
            return result

        except Exception as e:
            logger.error(f"PDF ingestion from bytes failed: {e}")
            return {
                "status": "error",
                "cached": False,
                "document": file_name,
                "message": f"Ingestion failed: {str(e)}",
            }

    def _load_from_cache(self, doc_hash: str, doc_name: str) -> Dict[str, Any]:
        """Load a previously cached FAISS index for a known document."""
        logger.info(f"Found cached FAISS index for '{doc_name}' (hash: {doc_hash})")

        self.vector_store = load_vector_store(self.embeddings, doc_hash=doc_hash)

        if self.vector_store is None:
            # Cache exists but failed to load — fall through to reprocess
            logger.warning("Cached index found but failed to load. Will reprocess.")
            return {
                "status": "error",
                "cached": True,
                "document": doc_name,
                "message": "Cached index is corrupted. Please re-upload the document.",
            }

        # Estimate chunk count from the index size
        try:
            chunk_count = self.vector_store.index.ntotal
        except Exception:
            chunk_count = 0

        self._update_state(doc_name, doc_hash, chunk_count)

        result = {
            "status": "success",
            "cached": True,
            "document": doc_name,
            "pages": 0,  # Unknown from cache
            "chunks": chunk_count,
            "message": f"Loaded cached index for '{doc_name}' — "
                       f"{chunk_count} chunks (skipped re-processing).",
        }
        logger.info(result["message"])
        return result

    def _update_state(self, doc_name: str, doc_hash: str, chunk_count: int) -> None:
        """Update internal pipeline state after ingestion."""
        self.is_document_loaded = True
        self.document_name = doc_name
        self.document_hash = doc_hash
        self.chunk_count = chunk_count

    # ── Query Processing ─────────────────────────────────────────

    def query(
        self,
        question: str,
        chat_history: List[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Process a user query through the RAG pipeline with routing.

        Args:
            question: User's question.
            chat_history: Optional list of prior Q&A dicts with keys
                          'question' and 'answer'. The last N turns
                          (per config.chat_context_window) are sent
                          as conversation context to the LLM.

        Returns:
            Dict with:
                - 'answer': Generated response
                - 'route': 'rag' or 'general'
                - 'sources': Retrieved context chunks (if RAG)
                - 'routing_info': Router decision details
        """
        if not question.strip():
            return {
                "answer": "Please provide a valid question.",
                "route": "error",
                "sources": [],
                "routing_info": {},
            }

        logger.info(f"Processing query: '{question[:80]}...'")

        # Trim chat history to the configured context window
        recent_history = []
        if chat_history:
            window = config.chat_context_window
            recent_history = chat_history[-window:]
            logger.info(
                f"Using {len(recent_history)} turn(s) of chat history as context "
                f"(window={window})."
            )

        # Step 1: Route the query
        routing = self.router.route(question, has_document=self.is_document_loaded)

        if routing["route"] == "rag" and self.vector_store is not None:
            # Step 2a: RAG path — retrieve and generate
            return self._handle_rag_query(question, routing, recent_history)
        else:
            # Step 2b: General path — direct LLM
            return self._handle_general_query(question, routing, recent_history)

    def _handle_rag_query(
        self,
        question: str,
        routing: Dict[str, Any],
        chat_history: List[Dict[str, str]],
    ) -> Dict[str, Any]:
        """Handle a query via the RAG pipeline with conversation memory."""
        logger.info("Handling query via RAG pipeline.")

        try:
            # Retrieve relevant chunks
            chunks = retrieve_relevant_chunks(self.vector_store, question)

            if not chunks:
                logger.warning("No relevant chunks found, falling back to general.")
                return self._handle_general_query(
                    question,
                    {**routing, "reason": "No relevant chunks found in document."},
                    chat_history,
                )

            # Generate response with context + history
            if chat_history:
                answer = self.llm_client.generate_with_context_and_history(
                    question, chunks, chat_history
                )
            else:
                answer = self.llm_client.generate_with_context(question, chunks)

            return {
                "answer": answer,
                "route": "rag",
                "sources": chunks,
                "routing_info": routing,
            }

        except Exception as e:
            logger.error(f"RAG query failed: {e}")
            return {
                "answer": f"An error occurred while processing your question: {str(e)}",
                "route": "error",
                "sources": [],
                "routing_info": routing,
            }

    def _handle_general_query(
        self,
        question: str,
        routing: Dict[str, Any],
        chat_history: List[Dict[str, str]],
    ) -> Dict[str, Any]:
        """Handle a query via direct LLM generation with conversation memory."""
        logger.info("Handling query via direct LLM.")

        try:
            if chat_history:
                answer = self.llm_client.generate_with_history(question, chat_history)
            else:
                answer = self.llm_client.generate(question)

            return {
                "answer": answer,
                "route": "general",
                "sources": [],
                "routing_info": routing,
            }

        except Exception as e:
            logger.error(f"General query failed: {e}")
            return {
                "answer": f"An error occurred: {str(e)}",
                "route": "error",
                "sources": [],
                "routing_info": routing,
            }

    # ── Status ───────────────────────────────────────────────────

    def get_status(self) -> Dict[str, Any]:
        """Get the current status of the pipeline."""
        return {
            "document_loaded": self.is_document_loaded,
            "document_name": self.document_name,
            "document_hash": self.document_hash,
            "chunks_indexed": self.chunk_count,
            "model": config.llm_model,
            "embedding_model": config.embedding_model,
        }
