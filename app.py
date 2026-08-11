import streamlit as st
import rag_engine
import os

st.set_page_config(
    page_title="FinRAG - Investment Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Header banner */
.hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #0f172a 100%);
    border: 1px solid rgba(59, 130, 246, 0.3);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    text-align: center;
}
.hero-banner h1 {
    color: #f0f9ff;
    font-size: 2.2rem;
    font-weight: 700;
    margin: 0 0 0.4rem 0;
    letter-spacing: -0.5px;
}
.hero-banner p {
    color: #93c5fd;
    font-size: 1rem;
    margin: 0;
}

/* Source citation card */
.source-card {
    background: #0f172a;
    border: 1px solid rgba(59, 130, 246, 0.25);
    border-left: 4px solid #3b82f6;
    border-radius: 10px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.7rem;
}
.source-card .meta {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.5rem;
}
.source-card .page-badge {
    background: rgba(59, 130, 246, 0.15);
    color: #93c5fd;
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 0.75rem;
    font-weight: 600;
}
.source-card .score-badge {
    color: #34d399;
    font-size: 0.78rem;
    font-weight: 600;
}
.source-card .snippet {
    color: #94a3b8;
    font-size: 0.82rem;
    line-height: 1.5;
}
.progress-bar-bg {
    background: #1e293b;
    border-radius: 99px;
    height: 4px;
    margin-top: 6px;
}
.progress-bar-fill {
    background: linear-gradient(90deg, #3b82f6, #34d399);
    border-radius: 99px;
    height: 4px;
}

/* Sidebar stat pill */
.stat-pill {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 0.6rem 0.9rem;
    margin-bottom: 0.5rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.stat-pill .stat-label { color: #64748b; font-size: 0.78rem; }
.stat-pill .stat-value { color: #e2e8f0; font-size: 0.82rem; font-weight: 600; }

/* Chat input area */
.stChatInputContainer { border-top: 1px solid #1e293b !important; }

/* Status dot */
.status-dot-green { display:inline-block; width:8px; height:8px; background:#22c55e; border-radius:50%; margin-right:6px; }
.status-dot-red   { display:inline-block; width:8px; height:8px; background:#ef4444; border-radius:50%; margin-right:6px; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state init
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Knowledge Base")

    # Live stats
    try:
        stats = rag_engine.get_db_stats()
        status_dot = "status-dot-green" if stats["status"] == "ready" else "status-dot-red"
        status_label = "Ready" if stats["status"] == "ready" else "Empty"
        st.markdown(f"""
        <div class="stat-pill"><span class="stat-label"><span class="{status_dot}"></span>Status</span><span class="stat-value">{status_label}</span></div>
        <div class="stat-pill"><span class="stat-label">📦 Chunks</span><span class="stat-value">{stats.get("total_chunks", 0):,}</span></div>
        <div class="stat-pill"><span class="stat-label">🔢 Embed Dim</span><span class="stat-value">{stats.get("embedding_dim", "N/A")}</span></div>
        <div class="stat-pill"><span class="stat-label">🤖 Embed Model</span><span class="stat-value">bge-small-en-v1.5</span></div>
        <div class="stat-pill"><span class="stat-label">⚡ LLM</span><span class="stat-value">LLaMA 3.1 8B</span></div>
        """, unsafe_allow_html=True)
    except Exception as e:
        st.error(f"Could not load stats: {e}")

    st.divider()

    # Document ingestion
    st.markdown("## 📄 Ingest Document")

    source_option = st.radio(
        "Document source:",
        ["Use default (Investment Analysis PDF)", "Upload a new PDF"],
        label_visibility="collapsed",
    )

    uploaded_file = None
    if source_option == "Upload a new PDF":
        uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"])

    top_k = st.slider("Retrieved chunks (top-k)", min_value=2, max_value=8, value=4,
                      help="Number of document chunks retrieved per query")

    if st.button("🚀 Ingest & Index", use_container_width=True, type="primary"):
        with st.spinner("Parsing PDF and chunking text..."):
            try:
                if uploaded_file is not None:
                    chunks = rag_engine.ingest_pdf(uploaded_file.read())
                elif os.path.exists(rag_engine.DEFAULT_PDF):
                    chunks = rag_engine.ingest_pdf(rag_engine.DEFAULT_PDF)
                else:
                    st.error("Default PDF not found. Please upload a PDF.")
                    chunks = None

                if chunks:
                    st.success(f"Split into **{len(chunks)}** chunks.")
                    prog = st.progress(0, text="Embedding & uploading to Firebase...")

                    def update_progress(current, total):
                        prog.progress(current / total, text=f"Uploaded {current}/{total} chunks...")

                    num = rag_engine.store_chunks_in_firebase(chunks, progress_callback=update_progress)
                    prog.empty()
                    st.success(f"✅ {num} chunks stored in Firebase!")
                    st.rerun()
            except Exception as e:
                st.error(f"Ingestion error: {e}")

    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------
st.markdown("""
<div class="hero-banner">
  <h1>📈 FinRAG — Investment Intelligence</h1>
  <p>Retrieval-Augmented Generation · Powered by LLaMA 3.1 · Firebase Vector Store · HuggingFace Embeddings</p>
</div>
""", unsafe_allow_html=True)

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "sources" in msg:
            with st.expander(f"📚 {len(msg['sources'])} Source Chunks"):
                for score, text, page_num in msg["sources"]:
                    pct = int(score * 100)
                    snippet = text[:280].replace("\n", " ") + "..."
                    st.markdown(f"""
                    <div class="source-card">
                      <div class="meta">
                        <span class="page-badge">Page {page_num}</span>
                        <span class="score-badge">Similarity: {pct}%</span>
                      </div>
                      <div class="progress-bar-bg"><div class="progress-bar-fill" style="width:{pct}%"></div></div>
                      <div class="snippet" style="margin-top:0.5rem">{snippet}</div>
                    </div>
                    """, unsafe_allow_html=True)

# Chat input
if query := st.chat_input("Ask anything about the document..."):
    # Check if KB is ready
    try:
        stats = rag_engine.get_db_stats()
        if stats["status"] == "empty":
            st.warning("⚠️ Knowledge base is empty. Please ingest a document first using the sidebar.")
            st.stop()
    except Exception:
        pass

    # Display user message
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # Stream assistant response
    with st.chat_message("assistant"):
        try:
            token_gen, source_chunks = rag_engine.generate_answer_stream(query, top_k=top_k)
            response_text = st.write_stream(token_gen)

            with st.expander(f"📚 {len(source_chunks)} Source Chunks"):
                for score, text, page_num in source_chunks:
                    pct = int(score * 100)
                    snippet = text[:280].replace("\n", " ") + "..."
                    st.markdown(f"""
                    <div class="source-card">
                      <div class="meta">
                        <span class="page-badge">Page {page_num}</span>
                        <span class="score-badge">Similarity: {pct}%</span>
                      </div>
                      <div class="progress-bar-bg"><div class="progress-bar-fill" style="width:{pct}%"></div></div>
                      <div class="snippet" style="margin-top:0.5rem">{snippet}</div>
                    </div>
                    """, unsafe_allow_html=True)

            st.session_state.messages.append({
                "role": "assistant",
                "content": response_text,
                "sources": source_chunks,
            })
        except Exception as e:
            err_msg = f"Error generating answer: {e}"
            st.error(err_msg)
            st.session_state.messages.append({"role": "assistant", "content": err_msg})
