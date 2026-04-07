# AI Document Intelligence System

A Retrieval-Augmented Generation (RAG) system that lets you upload PDF documents and ask questions about their content. Answers are grounded in the document text using semantic retrieval (FAISS) and a large language model (Groq/LLaMA 3.3 70B).

---

## Overview

This system processes a PDF document by splitting it into chunks, embedding them into a vector store, and retrieving the most relevant chunks at query time. The retrieved context is injected into an LLM prompt to produce answers that are grounded in the document — not hallucinated. A keyword-based query router determines whether to use document retrieval (RAG) or answer directly via the LLM.

The application supports multi-turn conversations with session memory, persistent FAISS caching (so the same document is never re-processed), and runs through a Streamlit web interface.

---

## Features

| Feature | Description |
|---------|-------------|
| **PDF Ingestion** | Upload and extract text from PDF documents using PyPDF |
| **Recursive Chunking** | Splits text into overlapping chunks (1000 chars, 200 overlap) for retrieval |
| **Local Embeddings** | Uses HuggingFace `all-MiniLM-L6-v2` — runs locally, no API cost |
| **FAISS Vector Store** | Similarity search with persistent disk caching (hash-based deduplication) |
| **Context-Grounded Answers** | LLM responses are strictly based on retrieved document chunks |
| **Query Routing** | Keyword heuristics route document queries to RAG, general queries to direct LLM |
| **Session Memory** | Chat history is maintained across questions; follow-up questions work naturally |
| **Anti-Hallucination Prompts** | Strict system prompts prevent the LLM from generating unsupported claims |
| **Streamlit UI** | Dark-themed chat interface with source chunk inspection |

---

## Architecture

```
                    ┌─────────────┐
                    │  User Query │
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │Query Router │
                    │ (keyword    │
                    │  heuristic) │
                    └──┬───────┬──┘
                       │       │
              Document │       │ General
               Query   │       │ Query
                       │       │
              ┌────────▼──┐  ┌─▼──────────┐
              │   FAISS   │  │  Direct LLM│
              │ Retriever │  │  (Groq API)│
              └────┬──────┘  └─────┬──────┘
                   │               │
              ┌────▼──────┐        │
              │ Relevant  │        │
              │  Chunks   │        │
              └────┬──────┘        │
                   │               │
              ┌────▼──────┐        │
              │ LLM + RAG │        │
              │ (Context  │        │
              │  Grounded)│        │
              └────┬──────┘        │
                   │               │
                   └───────┬───────┘
                           │
                    ┌──────▼──────┐
                    │  Response   │
                    └─────────────┘
```

**Document Ingestion Pipeline:**

```
PDF Upload → Text Extraction → Recursive Chunking → Embedding (MiniLM-L6)
                                                          │
                                                    FAISS Index
                                                    (cached to disk)
```

---

## Project Structure

```
AI Assistant/
├── app.py                  # Streamlit chat interface (session-stateful)
├── main.py                 # CLI entry point with interactive mode
│
├── rag/                    # Retrieval-Augmented Generation pipeline
│   ├── pipeline.py         # Orchestrator: ingestion → retrieval → generation
│   ├── retriever.py        # FAISS vector store, hashing, persistence
│   ├── embeddings.py       # HuggingFace embedding model (singleton)
│   ├── loader.py           # PDF loading (file path and raw bytes)
│   └── chunking.py         # Recursive text splitting
│
├── llm/                    # Language model interaction
│   └── groq_client.py      # Groq API wrapper with strict RAG prompts
│
├── agents/                 # Query classification
│   └── router.py           # Keyword-based query routing (RAG vs. general)
│
├── utils/                  # Shared utilities
│   ├── config.py           # Centralized configuration (dataclass)
│   └── logger.py           # Rotating file + console logger
│
├── data/                   # Place PDF files here for CLI testing
├── assets/                 # Architecture diagrams
├── .env.example            # Environment variable template
├── requirements.txt        # Python dependencies
└── README.md
```

---

## Setup

### Prerequisites

- Python 3.10+
- A [Groq API key](https://console.groq.com/) (free tier available)

### Installation

```bash
# 1. Clone the repository
git clone <repository-url>
cd "AI Assistant"

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
copy .env.example .env       # Windows
# cp .env.example .env       # macOS/Linux

# 5. Edit .env and add your Groq API key
# GROQ_API_KEY=your_actual_key_here
```

### Running

**Web UI:**
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

**CLI (interactive mode):**
```bash
python main.py --pdf data/sample.pdf --interactive
```

**CLI (single query):**
```bash
python main.py --pdf data/sample.pdf --query "What is this document about?"
```

---

## Usage

1. **Upload** a PDF document via the sidebar
2. **Click** "Process Document" — the system extracts text, chunks it, and builds a FAISS index
3. **Ask questions** in the chat input — answers are grounded in the document content
4. **Ask follow-up questions** — the system uses chat history for context
5. **View source chunks** — expand the sources panel under any RAG answer to see which parts of the document were used

Re-uploading the same PDF skips re-processing (detected via MD5 hash).

---

## Configuration

All settings are in `utils/config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `llm_model` | `llama-3.3-70b-versatile` | Groq model used for generation |
| `llm_temperature` | `0.1` | Low temperature for factual responses |
| `embedding_model` | `all-MiniLM-L6-v2` | Local HuggingFace embedding model |
| `chunk_size` | `1000` | Characters per text chunk |
| `chunk_overlap` | `200` | Overlap between adjacent chunks |
| `top_k` | `4` | Number of chunks retrieved per query |
| `chat_context_window` | `5` | Recent Q&A pairs included in LLM prompt |

---

## Limitations

- **Retrieval quality**: Answers depend on whether the right chunks are retrieved. Vague or abstract queries may not match relevant passages.
- **Context window**: Only the top-k retrieved chunks are sent to the LLM. Information spread across many pages may be missed.
- **PDF quality**: Scanned PDFs or documents with complex layouts (tables, images) may not extract cleanly.
- **Single document**: Currently supports one document at a time per session.
- **Keyword routing**: The query router uses heuristics, not an LLM classifier. Some queries may be misrouted.

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Orchestration | LangChain |
| Vector Store | FAISS (faiss-cpu) |
| Embeddings | HuggingFace Sentence Transformers |
| LLM | Groq API (LLaMA 3.3 70B) |
| PDF Parsing | PyPDF |
| Web Interface | Streamlit |
| Configuration | python-dotenv |

---

## Future Improvements

- Multi-document support (query across multiple PDFs)
- LLM-based query routing (replace keyword heuristics)
- Streaming LLM responses (token-by-token output)
- Hybrid search (dense + sparse retrieval)
- Evaluation framework (retrieval precision, answer faithfulness)

---

## License

This project is for educational and demonstration purposes.
