"""
Groq LLM Client Module

Production-improved version with:

* Strict anti-hallucination prompts
* Strong grounding enforcement
* Better context formatting
* Improved response structure
* Conversation-aware RAG
"""

from typing import List, Dict, Any

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from utils.config import config
from utils.logger import get_logger

logger = get_logger(__name__)

# ── STRICT PROMPT TEMPLATES ─────────────────────────────────────────

RAG_SYSTEM_PROMPT = """You are a STRICT document question-answering system.

You MUST follow these rules:

1. Answer ONLY using the provided context.
2. Do NOT use any external knowledge.
3. If the answer is NOT present in the context, respond EXACTLY with:
   "The document does not contain enough information to answer this question."
4. Do NOT guess, infer, or assume anything.
5. Do NOT use words like "appears", "might", "possibly".
6. Be precise and directly answer the question.

Answer format:

* First: Direct answer
* Then: Supporting evidence from context

---

CONTEXT:
{context}
---------

"""

RAG_WITH_HISTORY_SYSTEM_PROMPT = """You are a STRICT document question-answering system in a multi-turn conversation.

You MUST follow these rules:

1. Use chat history ONLY to understand references (like "this", "that").
2. Answer ONLY using the provided context.
3. Do NOT use external knowledge.
4. If answer is not in context, respond EXACTLY with:
   "The document does not contain enough information to answer this question."
5. Do NOT guess or generalize.

Answer format:

* Direct answer
* Supporting evidence from context

---

CONTEXT:
{context}
---------

"""

GENERAL_SYSTEM_PROMPT = """You are a helpful and precise AI assistant.

* Provide clear, structured answers.
* If unsure, say so honestly.
* Do not hallucinate unknown facts.
"""

GENERAL_WITH_HISTORY_SYSTEM_PROMPT = """You are a helpful AI assistant in a multi-turn conversation.

* Use chat history for continuity.
* Provide clear and accurate answers.
* If unsure, say so honestly.
"""


class GroqClient:
    """
    Client for interacting with the Groq LLM API.

    Provides methods for:
    - Direct generation (general questions)
    - Context-augmented generation (RAG pipeline)
    - Conversation-aware generation (with chat history)
    """

    def __init__(self, api_key: str = None, model: str = None):
        self.api_key = api_key or config.groq_api_key
        self.model = model or config.llm_model

        if not self.api_key:
            raise ValueError("Groq API key missing. Set GROQ_API_KEY in .env")

        logger.info(f"Initializing Groq client with model: {self.model}")

        try:
            self.llm = ChatGroq(
                api_key=self.api_key,
                model=self.model,
                temperature=config.llm_temperature,
                max_tokens=config.llm_max_tokens,
            )
            logger.info("Groq client initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize Groq client: {e}")
            raise RuntimeError(f"Initialization failed: {e}")

    # ── CHAT HISTORY BUILDER ────────────────────────────────────────

    def _build_history_messages(self, chat_history: List[Dict[str, str]]) -> List:
        messages = []
        for turn in chat_history:
            messages.append(HumanMessage(content=turn["question"]))
            messages.append(AIMessage(content=turn["answer"]))
        return messages

    # ── CONTEXT FORMATTER (IMPROVED) ───────────────────────────────

    def _format_context(self, context_chunks: List[Dict[str, Any]]) -> str:
        context_parts = []

        for i, chunk in enumerate(context_chunks, 1):
            content = chunk.get("content", chunk) if isinstance(chunk, dict) else str(chunk)
            metadata = chunk.get("metadata", {}) if isinstance(chunk, dict) else {}

            source = metadata.get("source", "Unknown")
            page = metadata.get("page", "?")

            context_parts.append(
                f"CHUNK {i}:\n{content}\n(Source: {source}, Page: {page})"
            )

        return "\n\n====================\n\n".join(context_parts)

    # ── GENERAL GENERATION ─────────────────────────────────────────

    def generate(self, query: str) -> str:
        try:
            messages = [
                SystemMessage(content=GENERAL_SYSTEM_PROMPT),
                HumanMessage(content=f"Question: {query}"),
            ]
            response = self.llm.invoke(messages)
            return response.content
        except Exception as e:
            logger.error(f"General generation failed: {e}")
            raise RuntimeError(f"LLM error: {e}")

    def generate_with_history(self, query: str, chat_history: List[Dict[str, str]]) -> str:
        try:
            messages = [SystemMessage(content=GENERAL_WITH_HISTORY_SYSTEM_PROMPT)]
            messages.extend(self._build_history_messages(chat_history))
            messages.append(HumanMessage(content=f"Question: {query}"))

            response = self.llm.invoke(messages)
            return response.content
        except Exception as e:
            logger.error(f"General generation with history failed: {e}")
            raise RuntimeError(f"LLM error: {e}")

    # ── RAG GENERATION ─────────────────────────────────────────────

    def generate_with_context(self, query: str, context_chunks: List[Dict[str, Any]]) -> str:
        if not context_chunks:
            logger.warning("No context — fallback to general")
            return self.generate(query)

        context_text = self._format_context(context_chunks)

        try:
            system_prompt = RAG_SYSTEM_PROMPT.format(context=context_text)

            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=f"Question: {query}"),
            ]

            response = self.llm.invoke(messages)
            return response.content

        except Exception as e:
            logger.error(f"RAG generation failed: {e}")
            raise RuntimeError(f"RAG error: {e}")

    def generate_with_context_and_history(
        self,
        query: str,
        context_chunks: List[Dict[str, Any]],
        chat_history: List[Dict[str, str]],
    ) -> str:

        if not context_chunks:
            return self.generate_with_history(query, chat_history)

        context_text = self._format_context(context_chunks)

        try:
            system_prompt = RAG_WITH_HISTORY_SYSTEM_PROMPT.format(context=context_text)

            messages = [SystemMessage(content=system_prompt)]
            messages.extend(self._build_history_messages(chat_history))
            messages.append(HumanMessage(content=f"Question: {query}"))

            response = self.llm.invoke(messages)
            return response.content

        except Exception as e:
            logger.error(f"RAG with history failed: {e}")
            raise RuntimeError(f"RAG error: {e}")
