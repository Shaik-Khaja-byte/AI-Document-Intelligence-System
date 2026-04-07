"""
AI Document Intelligence System — Streamlit Web Interface

A production-grade chat UI for uploading PDFs, asking questions,
and receiving AI-powered answers grounded in document content.
Supports multi-turn conversations with persistent document state.
"""

import streamlit as st
import time

# ── Page Configuration ───────────────────────────────────────
st.set_page_config(
    page_title="AI Document Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Global ────────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* ── Header ────────────────────────────────────── */
    .main-header {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        border: 1px solid rgba(255,255,255,0.08);
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .main-header h1 {
        color: #ffffff;
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .main-header p {
        color: rgba(255,255,255,0.65);
        font-size: 0.95rem;
        margin: 0.4rem 0 0 0;
    }

    /* ── Status Badges ─────────────────────────────── */
    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.3px;
    }
    .badge-success {
        background: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .badge-warning {
        background: rgba(245, 158, 11, 0.15);
        color: #f59e0b;
        border: 1px solid rgba(245, 158, 11, 0.3);
    }
    .badge-info {
        background: rgba(99, 102, 241, 0.15);
        color: #818cf8;
        border: 1px solid rgba(99, 102, 241, 0.3);
    }
    .badge-cached {
        background: rgba(56, 189, 248, 0.15);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.3);
    }

    /* ── Cards ─────────────────────────────────────── */
    .metric-card {
        background: linear-gradient(145deg, #1e1e2e, #2a2a3e);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 4px 16px rgba(0,0,0,0.2);
    }
    .metric-card .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #818cf8;
    }
    .metric-card .metric-label {
        font-size: 0.75rem;
        color: rgba(255,255,255,0.5);
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-top: 4px;
    }

    /* ── Answer Box ────────────────────────────────── */
    .answer-box {
        background: linear-gradient(145deg, #1a1a2e, #16213e);
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-left: 4px solid #818cf8;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        line-height: 1.7;
    }

    /* ── Source Chunks ─────────────────────────────── */
    .source-chunk {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin: 0.6rem 0;
        font-size: 0.85rem;
        line-height: 1.6;
    }
    .source-chunk .chunk-header {
        color: #818cf8;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 6px;
    }

    /* ── Route Tag ─────────────────────────────────── */
    .route-tag {
        display: inline-flex;
        align-items: center;
        gap: 4px;
        padding: 4px 12px;
        border-radius: 6px;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.6px;
    }
    .route-rag {
        background: rgba(16, 185, 129, 0.15);
        color: #10b981;
    }
    .route-general {
        background: rgba(245, 158, 11, 0.15);
        color: #f59e0b;
    }

    /* ── Sidebar ───────────────────────────────────── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29 0%, #1a1a2e 100%);
    }

    /* ── Hide Streamlit Defaults ───────────────────── */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════
# SESSION STATE — all persistent data lives here
# ═════════════════════════════════════════════════════════════════

def init_session_state():
    """Initialize all session state keys with defaults."""
    defaults = {
        "pipeline": None,           # RAGPipeline instance
        "chat_history": [],         # List of {question, answer, route, sources}
        "doc_ingested": False,      # Whether a document is currently loaded
        "doc_name": "",             # Name of the loaded document
        "doc_hash": "",             # MD5 hash of the loaded document
        "processing": False,        # Flag to prevent double-processing
    }
    for key, default in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default


init_session_state()


# ═════════════════════════════════════════════════════════════════
# PIPELINE MANAGEMENT
# ═════════════════════════════════════════════════════════════════

def initialize_pipeline() -> bool:
    """
    Initialize the RAG pipeline (cached in session state).

    Returns True on success, False on failure.
    """
    if st.session_state.pipeline is not None:
        return True

    try:
        from rag.pipeline import RAGPipeline
        st.session_state.pipeline = RAGPipeline()
        return True
    except Exception as e:
        st.error(f"❌ Failed to initialize pipeline: {e}")
        return False


def process_document(uploaded_file) -> None:
    """
    Process an uploaded PDF document through the RAG pipeline.

    Handles:
    - Duplicate detection (same file hash → skip re-processing)
    - FAISS cache lookup (previously processed → instant load)
    - Full ingestion (new document → load → chunk → embed → index)
    """
    if st.session_state.processing:
        return

    st.session_state.processing = True

    try:
        if not initialize_pipeline():
            return

        file_bytes = uploaded_file.getvalue()
        file_name = uploaded_file.name

        # Check if this exact document is already loaded in this session
        from rag.retriever import compute_document_hash
        new_hash = compute_document_hash(file_bytes)

        if new_hash == st.session_state.doc_hash and st.session_state.doc_ingested:
            st.info("📋 This document is already loaded. Ask away!")
            return

        # Process the document
        with st.spinner("🔄 Processing document..."):
            start_time = time.time()
            result = st.session_state.pipeline.ingest_pdf_bytes(file_bytes, file_name)
            elapsed = time.time() - start_time

        if result["status"] == "success":
            st.session_state.doc_ingested = True
            st.session_state.doc_name = file_name
            st.session_state.doc_hash = new_hash

            # Reset chat history for a new document (different hash),
            # but keep it if re-loading the same document from cache
            if not result.get("cached", False) or st.session_state.doc_hash != new_hash:
                st.session_state.chat_history = []

            if result.get("cached"):
                st.success(f"⚡ {result['message']} ({elapsed:.1f}s)")
            else:
                st.success(f"✅ {result['message']} ({elapsed:.1f}s)")
        else:
            st.error(f"❌ {result['message']}")

    except Exception as e:
        st.error(f"❌ An unexpected error occurred: {e}")

    finally:
        st.session_state.processing = False


# ═════════════════════════════════════════════════════════════════
# HEADER
# ═════════════════════════════════════════════════════════════════

st.markdown("""
<div class="main-header">
    <h1>🧠 AI Document Intelligence</h1>
    <p>Upload a PDF document and ask intelligent questions — powered by RAG + LLaMA 3.3</p>
</div>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════
# SIDEBAR
# ═════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("### 📁 Document Upload")
    st.markdown("---")

    uploaded_file = st.file_uploader(
        "Upload a PDF document",
        type=["pdf"],
        help="Upload a PDF file to analyze. You only need to upload once.",
        key="pdf_uploader",
    )

    if uploaded_file is not None:
        file_size_mb = len(uploaded_file.getvalue()) / (1024 * 1024)
        st.markdown(
            f'<span class="status-badge badge-info">📄 {uploaded_file.name} ({file_size_mb:.1f} MB)</span>',
            unsafe_allow_html=True,
        )

        if st.button("⚡ Process Document", use_container_width=True, key="process_btn"):
            process_document(uploaded_file)

    st.markdown("---")

    # ── Pipeline Status ──────────────────────────────────────
    st.markdown("### 📊 System Status")

    if st.session_state.pipeline is not None:
        status = st.session_state.pipeline.get_status()
        if status["document_loaded"]:
            st.markdown(
                '<span class="status-badge badge-success">● Document Loaded</span>',
                unsafe_allow_html=True,
            )
            st.markdown(f"**Document:** {status['document_name']}")
            st.markdown(f"**Chunks:** {status['chunks_indexed']}")
            st.markdown(f"**Hash:** `{status['document_hash'][:12]}...`")
        else:
            st.markdown(
                '<span class="status-badge badge-warning">○ No Document</span>',
                unsafe_allow_html=True,
            )
        st.markdown(f"**Model:** `{status['model']}`")
        st.markdown(f"**Embeddings:** `{status['embedding_model']}`")
    else:
        st.markdown(
            '<span class="status-badge badge-warning">○ Not Initialized</span>',
            unsafe_allow_html=True,
        )
        st.caption("Pipeline will initialize when you process a document.")

    st.markdown("---")

    # ── How It Works ─────────────────────────────────────────
    st.markdown("### ℹ️ How it works")
    st.markdown("""
    1. **Upload** a PDF document
    2. **Process** to extract, chunk & index
    3. **Ask** questions about the document
    4. **Receive** grounded, sourced answers

    The system uses **RAG** for document queries
    and falls back to **direct LLM** for general questions.

    💡 *Upload once → ask unlimited questions.*
    """)

    # ── Chat Controls ────────────────────────────────────────
    st.markdown("---")
    col_clear, col_count = st.columns([2, 1])
    with col_clear:
        if st.button("🗑️ Clear Chat", use_container_width=True, key="clear_chat_btn"):
            st.session_state.chat_history = []
            st.rerun()
    with col_count:
        st.markdown(
            f"**{len(st.session_state.chat_history)}** msgs",
        )


# ═════════════════════════════════════════════════════════════════
# MAIN CONTENT — METRICS + CHAT
# ═════════════════════════════════════════════════════════════════

# ── Metrics Row (visible when document is loaded) ────────────
if st.session_state.pipeline and st.session_state.doc_ingested:
    status = st.session_state.pipeline.get_status()
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">📄</div>
            <div class="metric-label">{status['document_name'][:20]}</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{status['chunks_indexed']}</div>
            <div class="metric-label">Chunks Indexed</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">🧠</div>
            <div class="metric-label">RAG Active</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        q_count = len([m for m in st.session_state.chat_history if m.get("question")])
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{q_count}</div>
            <div class="metric-label">Questions Asked</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")


# ── Chat Interface ───────────────────────────────────────────
st.markdown("### 💬 Ask a Question")

# Display full chat history
for i, entry in enumerate(st.session_state.chat_history):
    # User message
    with st.chat_message("user"):
        st.markdown(entry["question"])

    # Assistant message
    with st.chat_message("assistant"):
        route = entry.get("route", "general")
        route_class = "route-rag" if route == "rag" else "route-general"
        route_icon = "📚" if route == "rag" else "💡"
        route_label = "Document RAG" if route == "rag" else "General LLM"

        st.markdown(
            f'<span class="route-tag {route_class}">{route_icon} {route_label}</span>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="answer-box">{entry["answer"]}</div>',
            unsafe_allow_html=True,
        )

        # Show sources if RAG route
        if entry.get("sources"):
            with st.expander(f"📚 View Source Chunks ({len(entry['sources'])})", expanded=False):
                for j, src in enumerate(entry["sources"], 1):
                    score = src.get("score", "N/A")
                    source = src.get("metadata", {}).get("source", "Unknown")
                    page = src.get("metadata", {}).get("page", "?")
                    st.markdown(f"""
                    <div class="source-chunk">
                        <div class="chunk-header">chunk {j} · page {page} · score: {score} · {source}</div>
                        {src['content'][:500]}{'...' if len(src['content']) > 500 else ''}
                    </div>
                    """, unsafe_allow_html=True)


# ── Query Input ──────────────────────────────────────────────
query = st.chat_input(
    placeholder="Ask a question about your document or anything else...",
    key="query_input",
)

if query:
    # Initialize pipeline if needed
    if not initialize_pipeline():
        st.stop()

    # Display user message immediately
    with st.chat_message("user"):
        st.markdown(query)

    # Generate response with chat history
    with st.chat_message("assistant"):
        with st.spinner("🔍 Thinking..."):
            # Pass chat history for conversational context
            result = st.session_state.pipeline.query(
                question=query,
                chat_history=st.session_state.chat_history,
            )

        route = result.get("route", "general")
        route_class = "route-rag" if route == "rag" else "route-general"
        route_icon = "📚" if route == "rag" else "💡"
        route_label = "Document RAG" if route == "rag" else "General LLM"

        st.markdown(
            f'<span class="route-tag {route_class}">{route_icon} {route_label}</span>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="answer-box">{result["answer"]}</div>',
            unsafe_allow_html=True,
        )

        # Show sources
        if result.get("sources"):
            with st.expander(f"📚 View Source Chunks ({len(result['sources'])})", expanded=False):
                for i, src in enumerate(result["sources"], 1):
                    score = src.get("score", "N/A")
                    source = src.get("metadata", {}).get("source", "Unknown")
                    page = src.get("metadata", {}).get("page", "?")
                    st.markdown(f"""
                    <div class="source-chunk">
                        <div class="chunk-header">chunk {i} · page {page} · score: {score} · {source}</div>
                        {src['content'][:500]}{'...' if len(src['content']) > 500 else ''}
                    </div>
                    """, unsafe_allow_html=True)

    # Save to chat history (after display, so it persists on rerun)
    st.session_state.chat_history.append({
        "question": query,
        "answer": result["answer"],
        "route": result.get("route", "general"),
        "sources": result.get("sources", []),
    })

    # Trim chat history if it exceeds max
    from utils.config import config
    if len(st.session_state.chat_history) > config.max_chat_history:
        st.session_state.chat_history = st.session_state.chat_history[-config.max_chat_history:]


# ── Empty State (no chat yet, no document) ───────────────────
if not st.session_state.chat_history and not st.session_state.doc_ingested:
    st.markdown("---")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        #### 📄 Upload
        Upload any PDF document to get started.
        Reports, papers, manuals — anything goes.
        """)
    with col2:
        st.markdown("""
        #### 🔍 Analyze
        The system chunks, embeds, and indexes
        your document for intelligent retrieval.
        """)
    with col3:
        st.markdown("""
        #### 💡 Ask
        Ask questions and get answers grounded
        in your document's actual content.
        Upload once — ask unlimited questions.
        """)
