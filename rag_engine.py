import os
import re
import hashlib
from typing import List, Dict, Tuple
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss

try:
    from groq import Groq
except ImportError:
    Groq = None

try:
    from langfuse import observe
    LANGFUSE_AVAILABLE = True
except Exception:
    LANGFUSE_AVAILABLE = False
    def observe(*args, **kwargs):
        def decorator(fn): return fn
        return decorator

class DocuMindRAG:
    """Small, transparent RAG implementation: PDF -> chunks -> embeddings -> FAISS -> Groq."""
    def __init__(self):
        self.embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.index = None
        self.chunks: List[Dict] = []
        self.sources = []
        self.dimension = self.embedder.get_sentence_embedding_dimension()

    @property
    def chunk_count(self):
        return len(self.chunks)

    @property
    def is_ready(self):
        return self.index is not None and len(self.chunks) > 0

    def _split_text(self, text, chunk_size=850, overlap=140):
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            return []
        pieces = []
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            if end < len(text):
                boundary = text.rfind(" ", start + int(chunk_size * .7), end)
                if boundary > start:
                    end = boundary
            part = text[start:end].strip()
            if part:
                pieces.append(part)
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)
        return pieces

    def ingest(self, uploaded_files):
        all_chunks = []
        sources = []
        for file in uploaded_files:
            reader = PdfReader(file)
            name = file.name
            sources.append(name)
            for page_no, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                for chunk_no, chunk in enumerate(self._split_text(text)):
                    all_chunks.append({
                        "text": chunk, "source": name, "page": page_no,
                        "chunk_id": f"{name}-{page_no}-{chunk_no}"
                    })
        if not all_chunks:
            raise ValueError("No extractable text found. Check that your PDFs contain selectable text.")
        texts = [c["text"] for c in all_chunks]
        vectors = self.embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        vectors = np.asarray(vectors, dtype="float32")
        index = faiss.IndexFlatIP(self.dimension)
        index.add(vectors)
        self.index = index
        self.chunks = all_chunks
        self.sources = sorted(set(sources))
        return len(all_chunks)

    @observe()
    def retrieve(self, question: str, top_k: int = 4):
        if not self.is_ready:
            raise RuntimeError("Please upload and process PDF documents first.")
        q_vec = self.embedder.encode([question], convert_to_numpy=True, normalize_embeddings=True)
        scores, indices = self.index.search(np.asarray(q_vec, dtype="float32"), min(top_k, len(self.chunks)))
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                item = dict(self.chunks[int(idx)])
                item["score"] = float(score)
                results.append(item)
        return results

    @observe()
    def answer(self, question: str, api_key: str, model: str = "llama-3.3-70b-versatile") -> Tuple[str, List[Dict]]:
        if not api_key:
            raise ValueError("Add your free Groq API key in the left sidebar.")
        if Groq is None:
            raise RuntimeError("Groq package is missing. Run: pip install -r requirements.txt")
        retrieved = self.retrieve(question)
        context = "\n\n".join(
            f"[Source: {x['source']}, page {x['page']}]\n{x['text']}" for x in retrieved
        )
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            temperature=0.1,
            messages=[
                {"role": "system", "content": (
                    "You are DocuMind, a careful document question-answering assistant. "
                    "Answer using ONLY the supplied context. If the answer is not present, "
                    "say: 'I could not find this information in the uploaded documents.' "
                    "Do not invent facts. Be clear and concise. Mention source file and page when useful.\n\n"
                    f"CONTEXT:\n{context}"
                )},
                {"role": "user", "content": question}
            ]
        )
        answer = response.choices[0].message.content
        sources = [{
            "source": x["source"], "page": x["page"], "score": x["score"],
            "preview": x["text"][:260] + ("..." if len(x["text"]) > 260 else "")
        } for x in retrieved]
        return answer, sources
