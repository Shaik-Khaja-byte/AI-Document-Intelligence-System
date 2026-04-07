"""
Query Router Module

Implements agent-like query routing to decide whether a user query
should be answered via RAG (document retrieval) or direct LLM call.
"""

from utils.logger import get_logger

logger = get_logger(__name__)

# Keywords that suggest the query is about an uploaded document
DOCUMENT_KEYWORDS = [
    "document", "pdf", "file", "paper", "report", "article",
    "page", "chapter", "section", "paragraph", "text",
    "author", "abstract", "conclusion", "summary", "table",
    "figure", "reference", "citation", "appendix",
    "mentioned", "stated", "described", "explained", "discussed",
    "according", "based on", "in the", "from the", "what does",
    "what is", "tell me about", "explain", "summarize",
    "content", "uploaded", "says", "written",
    # Follow-up / pronoun references (indicates continuing a doc conversation)
    "this", "that", "it", "its", "they", "them",
    "those", "these", "above", "previous", "earlier",
    "more", "also", "another", "elaborate", "detail",
]


class QueryRouter:
    """
    Routes user queries between RAG pipeline and direct LLM responses.

    Decision logic:
    - If a document is loaded AND the query seems document-related → RAG
    - Otherwise → direct LLM
    """

    def __init__(self, llm_client=None):
        """
        Initialize the router.

        Args:
            llm_client: Optional GroqClient for LLM-based classification
                        (used as a fallback for ambiguous queries).
        """
        self.llm_client = llm_client
        logger.info("QueryRouter initialized.")

    def route(self, query: str, has_document: bool = False) -> dict:
        """
        Determine how to handle a user query.

        Args:
            query: The user's question.
            has_document: Whether a document is currently loaded.

        Returns:
            Dict with:
                - 'route': 'rag' or 'general'
                - 'confidence': float between 0 and 1
                - 'reason': str explaining the routing decision
        """
        query_lower = query.lower().strip()

        # If no document is loaded, always go general
        if not has_document:
            logger.info(f"Routing to GENERAL (no document loaded): '{query[:60]}...'")
            return {
                "route": "general",
                "confidence": 1.0,
                "reason": "No document is currently loaded.",
            }

        # Count keyword matches
        keyword_hits = sum(1 for kw in DOCUMENT_KEYWORDS if kw in query_lower)
        keyword_score = min(keyword_hits / 3.0, 1.0)  # Normalize: 3+ hits = max

        # Heuristic: short greetings / meta-questions are usually general
        general_patterns = [
            "hello", "hi", "hey", "thanks", "thank you",
            "who are you", "what can you do", "help",
            "what's the weather", "tell me a joke",
        ]
        is_general = any(pattern in query_lower for pattern in general_patterns)

        if is_general and keyword_score < 0.5:
            logger.info(f"Routing to GENERAL (general pattern detected): '{query[:60]}...'")
            return {
                "route": "general",
                "confidence": 0.85,
                "reason": "Query appears to be a general conversation or greeting.",
            }

        # If keyword score is high enough, route to RAG
        if keyword_score >= 0.3:
            logger.info(
                f"Routing to RAG (keyword score: {keyword_score:.2f}): '{query[:60]}...'"
            )
            return {
                "route": "rag",
                "confidence": min(0.6 + keyword_score * 0.4, 1.0),
                "reason": f"Query contains {keyword_hits} document-related keyword(s).",
            }

        # Default: if a document is loaded, lean towards RAG
        # (user likely wants to ask about the document)
        logger.info(f"Routing to RAG (default — document is loaded): '{query[:60]}...'")
        return {
            "route": "rag",
            "confidence": 0.6,
            "reason": "Document is loaded; defaulting to document-based retrieval.",
        }
