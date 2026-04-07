"""
Configuration Management Module

Centralized configuration for the AI Document Intelligence System.
Loads environment variables from .env and provides typed defaults.
"""

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


@dataclass
class Config:
    """Application configuration with sensible defaults."""

    # ── API Keys ──────────────────────────────────────────────
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))

    # ── LLM Settings ─────────────────────────────────────────
    llm_model: str = "llama-3.3-70b-versatile"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 2048

    # ── Embedding Settings ───────────────────────────────────
    embedding_model: str = "all-MiniLM-L6-v2"

    # ── Chunking Settings ────────────────────────────────────
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # ── Retrieval Settings ───────────────────────────────────
    top_k: int = 4

    # ── Chat / Memory Settings ───────────────────────────────
    # Maximum number of Q&A turns stored in session history
    max_chat_history: int = 50
    # Number of recent Q&A pairs sent as context to the LLM
    chat_context_window: int = 5

    # ── Paths ────────────────────────────────────────────────
    data_dir: str = "data"
    faiss_index_dir: str = "faiss_index"
    # Directory for persistent, hash-based FAISS caches
    faiss_cache_dir: str = "faiss_cache"

    def validate(self) -> None:
        """Validate critical configuration values."""
        if not self.groq_api_key:
            raise ValueError(
                "GROQ_API_KEY is not set. "
                "Please add it to your .env file or set it as an environment variable."
            )

        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be less than "
                f"chunk_size ({self.chunk_size})"
            )

        if self.top_k <= 0:
            raise ValueError(f"top_k must be positive, got {self.top_k}")

        if self.chat_context_window <= 0:
            raise ValueError(
                f"chat_context_window must be positive, got {self.chat_context_window}"
            )


# Global config instance
config = Config()
