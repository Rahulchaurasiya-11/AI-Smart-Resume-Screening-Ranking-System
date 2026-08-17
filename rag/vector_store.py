"""
Vector Database Manager using FAISS and Sentence Transformers for RAG retrieval.
Supports persistent indexing, semantic chunking, and similarity search over resumes.
"""

import os
import pickle
import numpy as np
from typing import List, Dict, Any, Optional

try:
    import faiss
except ImportError:
    faiss = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

DEFAULT_INDEX_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "faiss_index")


class VectorStore:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", index_dir: str = DEFAULT_INDEX_DIR):
        self.model_name = model_name
        self.index_dir = index_dir
        self.encoder = None
        self.index = None
        self.documents = []  # List of metadata dicts corresponding to vector indices
        self.dimension = 384  # Default for all-MiniLM-L6-v2
        
        self._init_encoder()
        self._init_faiss_index()

    def _init_encoder(self):
        if SentenceTransformer:
            try:
                self.encoder = SentenceTransformer(self.model_name)
                self.dimension = self.encoder.get_sentence_embedding_dimension()
            except Exception as e:
                print(f"[VectorStore] SentenceTransformer init warning: {e}")
                self.encoder = None

    def _init_faiss_index(self):
        if faiss:
            # IndexFlatIP with normalized vectors performs cosine similarity
            self.index = faiss.IndexFlatIP(self.dimension)
        else:
            self.index = None

    def chunk_text(self, text: str, chunk_size: int = 400, overlap: int = 50) -> List[str]:
        """Splits resume text into overlapping character/word chunks."""
        words = text.split()
        if len(words) <= 60:
            return [text] if text.strip() else []
        
        chunks = []
        step = max(20, chunk_size - overlap)
        for i in range(0, len(words), step):
            chunk = " ".join(words[i:i + chunk_size])
            if chunk.strip():
                chunks.append(chunk)
        return chunks

    def add_resume(self, resume_id: int, candidate_name: str, text: str, skills: List[str]):
        """Chunks resume and adds embeddings to the FAISS index."""
        chunks = self.chunk_text(text)
        if not chunks:
            return
        
        doc_entries = []
        for i, chunk in enumerate(chunks):
            doc_entries.append({
                "resume_id": resume_id,
                "candidate_name": candidate_name,
                "skills": skills,
                "chunk_id": i,
                "content": chunk
            })

        if self.encoder and self.index is not None:
            try:
                embeddings = self.encoder.encode(chunks, convert_to_numpy=True, normalize_embeddings=True)
                embeddings = embeddings.astype(np.float32)
                self.index.add(embeddings)
                self.documents.extend(doc_entries)
                return
            except Exception as e:
                print(f"[VectorStore] FAISS embedding error: {e}")

        # Fallback list store if FAISS/encoder is unavailable
        self.documents.extend(doc_entries)

    def search(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        """Performs semantic vector similarity search for relevant resume chunks."""
        if not self.documents:
            return []

        if self.encoder and self.index is not None and self.index.ntotal > 0:
            try:
                query_vec = self.encoder.encode([query], convert_to_numpy=True, normalize_embeddings=True)
                query_vec = query_vec.astype(np.float32)
                scores, indices = self.index.search(query_vec, min(top_k, self.index.ntotal))
                
                results = []
                for score, idx in zip(scores[0], indices[0]):
                    if idx >= 0 and idx < len(self.documents):
                        doc = dict(self.documents[idx])
                        doc["similarity_score"] = float(score)
                        results.append(doc)
                return results
            except Exception as e:
                print(f"[VectorStore] Search error: {e}")

        # Fallback keyword match
        query_words = set(query.lower().split())
        scored = []
        for doc in self.documents:
            content_words = set(doc["content"].lower().split())
            overlap = len(query_words.intersection(content_words))
            scored.append((overlap, doc))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [dict(doc, similarity_score=0.5) for _, doc in scored[:top_k]]

    def save(self, folder_path: Optional[str] = None):
        """Persists the FAISS index and documents metadata."""
        save_dir = folder_path or self.index_dir
        os.makedirs(save_dir, exist_ok=True)
        
        index_file = os.path.join(save_dir, "faiss_index.bin")
        meta_file = os.path.join(save_dir, "documents_meta.pkl")
        
        if faiss and self.index is not None:
            faiss.write_index(self.index, index_file)
            
        with open(meta_file, "wb") as f:
            pickle.dump(self.documents, f)

    def load(self, folder_path: Optional[str] = None):
        """Loads FAISS index and documents from disk."""
        load_dir = folder_path or self.index_dir
        index_file = os.path.join(load_dir, "faiss_index.bin")
        meta_file = os.path.join(load_dir, "documents_meta.pkl")
        
        if os.path.exists(meta_file):
            with open(meta_file, "rb") as f:
                self.documents = pickle.load(f)
                
        if faiss and os.path.exists(index_file):
            self.index = faiss.read_index(index_file)
