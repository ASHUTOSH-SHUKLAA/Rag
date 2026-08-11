import os
import tempfile
import firebase_admin
import numpy as np
from groq import Groq
from firebase_admin import credentials, firestore
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Secret resolution: prefer st.secrets (Streamlit Cloud), fall back to .env
# ---------------------------------------------------------------------------
def _get_secret(key):
    try:
        import streamlit as st
        val = st.secrets.get(key)
        if val:
            return val
    except Exception:
        pass
    return os.getenv(key)


GROQ_API_KEY = _get_secret("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found. Add it to .env or Streamlit secrets.")

groq_client = Groq(api_key=GROQ_API_KEY)

# HuggingFace local embeddings - no API cost, runs on machine / cloud instance
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
embeddings_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

LLM_MODEL_NAME = "llama-3.1-8b-instant"
COLLECTION_NAME = "investment_book_chunks"
DEFAULT_PDF = "StockMarketAndInvestAnalysis.pdf.pdf"


# ---------------------------------------------------------------------------
# Firebase initialisation - supports file-based and secrets-based credentials
# ---------------------------------------------------------------------------
def init_firebase():
    if not firebase_admin._apps:
        try:
            import streamlit as st
            firebase_dict = dict(st.secrets["firebase"])
            # TOML escapes newlines - unescape for the RSA private key
            firebase_dict["private_key"] = firebase_dict["private_key"].replace("\\n", "\n")
            cred = credentials.Certificate(firebase_dict)
        except Exception:
            # Local dev fallback: read from firebase_credentials.json
            cred = credentials.Certificate("firebase_credentials.json")
        firebase_admin.initialize_app(cred)
    return firestore.client()


db = init_firebase()


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------
def ingest_pdf(source):
    """
    Accept either:
      - a file path string (local / default PDF)
      - raw bytes from st.file_uploader
    Returns a list of LangChain Document chunks.
    """
    if isinstance(source, bytes):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(source)
            tmp_path = tmp.name
        loader = PyPDFLoader(tmp_path)
        pages = loader.load()
        os.unlink(tmp_path)
    else:
        loader = PyPDFLoader(str(source))
        pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=150)
    return splitter.split_documents(pages)


def store_chunks_in_firebase(chunks, progress_callback=None):
    """
    Embed and store document chunks in Firestore.
    Calls progress_callback(current, total) if provided.
    """
    collection_ref = db.collection(COLLECTION_NAME)

    # Clear existing docs to avoid duplicates on re-upload
    for doc in collection_ref.stream():
        doc.reference.delete()

    num_chunks = len(chunks)
    batch_size = 50
    doc_id = 0

    for i in range(0, num_chunks, batch_size):
        batch_chunks = chunks[i: i + batch_size]
        batch_texts = [c.page_content for c in batch_chunks]
        batch_pages = [c.metadata.get("page", 0) + 1 for c in batch_chunks]
        batch_embeddings = embeddings_model.embed_documents(batch_texts)

        batch = db.batch()
        for text, page_num, embedding in zip(batch_texts, batch_pages, batch_embeddings):
            doc_ref = collection_ref.document(f"chunk_{doc_id}")
            batch.set(doc_ref, {
                "text": text,
                "page_num": page_num,
                "embedding": embedding,
                "vector_length": len(embedding),
            })
            doc_id += 1
        batch.commit()

        if progress_callback:
            progress_callback(min(i + batch_size, num_chunks), num_chunks)

    return num_chunks


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
def _cosine_similarity(v1, v2):
    v1, v2 = np.array(v1), np.array(v2)
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    return float(np.dot(v1, v2) / denom) if denom else 0.0


def retrieve_similar_chunks(query, top_k=4):
    """
    Returns a list of (score, text, page_num) tuples, sorted by score desc.
    """
    query_embedding = embeddings_model.embed_query(query)
    scored = []
    for doc in db.collection(COLLECTION_NAME).stream():
        data = doc.to_dict()
        emb = data.get("embedding")
        text = data.get("text")
        page_num = data.get("page_num", "N/A")
        if emb and text:
            score = _cosine_similarity(query_embedding, emb)
            scored.append((score, text, page_num))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]


# ---------------------------------------------------------------------------
# Generation (streaming)
# ---------------------------------------------------------------------------
def generate_answer_stream(query, top_k=4):
    """
    Returns (token_generator, source_chunks).
      token_generator: yields text tokens from the LLM (use with st.write_stream)
      source_chunks: list of (score, text, page_num)
    """
    source_chunks = retrieve_similar_chunks(query, top_k=top_k)
    context = "\n\n---\n\n".join([text for _, text, _ in source_chunks])

    system_prompt = (
        "You are a knowledgeable financial assistant. "
        "Answer the user question using ONLY the provided context. "
        "If the answer is not in the context, say so explicitly. "
        "Do NOT hallucinate or make up information. "
        "Be clear, concise, and well-structured."
    )
    user_prompt = f"Context from the document:\n{context}\n\nQuestion: {query}\n\nAnswer:"

    stream = groq_client.chat.completions.create(
        model=LLM_MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
        stream=True,
    )

    def token_generator():
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    return token_generator(), source_chunks


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------
def get_db_stats():
    """Return live stats about the current knowledge base."""
    docs = list(db.collection(COLLECTION_NAME).stream())
    if not docs:
        return {
            "total_chunks": 0,
            "embedding_model": EMBEDDING_MODEL_NAME,
            "llm_model": LLM_MODEL_NAME,
            "status": "empty",
        }
    sample = docs[0].to_dict()
    return {
        "total_chunks": len(docs),
        "embedding_dim": sample.get("vector_length", "N/A"),
        "embedding_model": EMBEDDING_MODEL_NAME,
        "llm_model": LLM_MODEL_NAME,
        "status": "ready",
    }
