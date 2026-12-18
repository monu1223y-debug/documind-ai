import os
import tempfile
import streamlit as st
from rag_engine import DocuMindRAG, LANGFUSE_AVAILABLE

st.set_page_config(page_title="DocuMind | AI Document Assistant", page_icon="📚", layout="wide")

st.markdown("""
<style>
.main {background:#f7f9fc}
.block-container {padding-top:2rem; max-width:1200px}
.hero {background:linear-gradient(110deg,#102a43,#0f766e);padding:1.5rem 2rem;border-radius:18px;color:white;margin-bottom:1.2rem}
.hero h1 {color:white;margin:0}
.hero p {color:#d8f3f0;margin:.4rem 0 0}
.small-muted {color:#64748b;font-size:.9rem}
[data-testid="stMetric"] {background:white;padding:14px;border-radius:12px;border:1px solid #e2e8f0}
</style>
<div class="hero">
<h1>📚 DocuMind</h1>
<p>Your AI-powered assistant for asking questions from PDF documents.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Configuration")
    groq_key = st.text_input("Groq API key", type="password", value=os.getenv("GROQ_API_KEY", ""))
    model = st.selectbox("LLM model", ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"], index=0)
    st.caption("Get a free API key at console.groq.com")
    st.divider()
    st.subheader("Observability")
    lf_ok = bool(os.getenv("LANGFUSE_SECRET_KEY") and os.getenv("LANGFUSE_PUBLIC_KEY"))
    st.write("Langfuse:", "🟢 Configured" if lf_ok else "⚪ Optional — not configured")
    if not LANGFUSE_AVAILABLE:
        st.caption("Install dependencies to enable Langfuse tracing.")
    st.divider()
    st.caption("Embeddings run locally using Sentence Transformers. No embedding API key is needed.")

if "rag" not in st.session_state:
    st.session_state.rag = DocuMindRAG()
if "messages" not in st.session_state:
    st.session_state.messages = []

rag = st.session_state.rag

left, right = st.columns([1.05, 1.7], gap="large")
with left:
    st.subheader("1. Upload your documents")
    uploads = st.file_uploader("Choose PDF files", type=["pdf"], accept_multiple_files=True)
    if st.button("Process documents", type="primary", use_container_width=True, disabled=not uploads):
        with st.spinner("Reading PDFs, creating chunks and indexing them..."):
            try:
                count = rag.ingest(uploads)
                st.session_state.messages = []
                st.success(f"Processed {len(uploads)} PDF(s) and indexed {count} text chunks.")
            except Exception as exc:
                st.error(f"Could not process documents: {exc}")
    st.metric("Indexed chunks", rag.chunk_count)
    if rag.sources:
        st.caption("Loaded files")
        for source in rag.sources:
            st.write(f"📄 {source}")
    st.info("Tip: Upload text-based PDFs. Scanned PDFs may require OCR before they can be searched.")

with right:
    st.subheader("2. Ask questions")
    if not rag.is_ready:
        st.warning("Upload and process at least one PDF to start asking questions.")
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Sources used"):
                    for item in msg["sources"]:
                        st.write(f"**{item['source']}** — page {item['page']} (similarity: {item['score']:.3f})")
                        st.caption(item["preview"])
    question = st.chat_input("Ask something about your uploaded documents...", disabled=not rag.is_ready)
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching your documents and generating an answer..."):
                try:
                    answer, sources = rag.answer(question, groq_key, model)
                    st.markdown(answer)
                    if sources:
                        with st.expander("Sources used", expanded=True):
                            for item in sources:
                                st.write(f"**{item['source']}** — page {item['page']} (similarity: {item['score']:.3f})")
                                st.caption(item["preview"])
                    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
                except Exception as exc:
                    st.error(str(exc))

st.divider()
st.markdown("<p class='small-muted'>DocuMind Mini Project · RAG pipeline · Local semantic search · Groq generation · Optional Langfuse observability</p>", unsafe_allow_html=True)
