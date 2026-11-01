import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Any, Optional
import faiss
import numpy as np
from embedding import EmbeddingPipeline

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    chunk_id: str
    text: str
    source: str
    page: Optional[int]
    score: float


class FaissVectorStore:
    def __init__(self, persist_dir: str = "faiss_store", embedder: Optional[EmbeddingPipeline] = None):
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)
        self.embedder = embedder or EmbeddingPipeline()
        self.index = None
        self.chunks = []

    def _path(self, name: str) -> str:
        return os.path.join(self.persist_dir, name)

    def exists(self) -> bool:
        return all(os.path.exists(self._path(n)) for n in ("faiss.index", "chunks.jsonl", "index_info.json"))

    def build_from_documents(self, documents: List[Any]):
        logger.info("Building vector store from %d raw documents", len(documents))
        chunks = self.embedder.chunk_documents(documents)
        embeddings = self.embedder.embed_chunks(chunks)
        records = [
            {
                "chunk_id": c.metadata["chunk_id"],
                "source": c.metadata.get("source", ""),
                "page": c.metadata.get("page"),
                "chunk_index": c.metadata["chunk_index"],
                "text": c.page_content,
            }
            for c in chunks
        ]
        self.index = None
        self.chunks = []
        self.add_embeddings(embeddings, records)
        self.save()

    def add_embeddings(self, embeddings: np.ndarray, records: List[dict]):
        if self.index is None:
            self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)
        self.chunks.extend(records)
        logger.info("Added %d vectors to Faiss index", embeddings.shape[0])

    # .index = searchable vectors
    # .jsonl = text and provenance for those vectors, one line per vector
    # plain JSON on purpose: pickle.load would run any code the file contains
    def save(self):
        faiss.write_index(self.index, self._path("faiss.index"))
        with open(self._path("chunks.jsonl"), "w", encoding="utf-8") as f:
            for record in self.chunks:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        info = {
            "embedding_model": self.embedder.model_name,
            "revision": self.embedder.revision,
            "dimension": self.embedder.dimension,
            "chunk_size": self.embedder.chunk_size,
            "chunk_overlap": self.embedder.chunk_overlap,
            "num_chunks": len(self.chunks),
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        with open(self._path("index_info.json"), "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
        logger.info("Saved %d chunks to %s", len(self.chunks), self.persist_dir)

    def load(self):
        with open(self._path("index_info.json"), encoding="utf-8") as f:
            info = json.load(f)
        if info["embedding_model"] != self.embedder.model_name or info["dimension"] != self.embedder.dimension:
            raise ValueError(
                f"Index in {self.persist_dir} was built with {info['embedding_model']} ({info['dimension']}d), "
                f"but the configured model is {self.embedder.model_name} ({self.embedder.dimension}d). Rebuild it."
            )
        faiss_path = self._path("faiss.index") #vector store
        self.index = faiss.read_index(faiss_path)
        with open(self._path("chunks.jsonl"), encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f if line.strip()]
        logger.info("Loaded %d chunks from %s", len(self.chunks), self.persist_dir)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[SearchResult]:
        scores, ids = self.index.search(query_embedding, top_k)
        results = []
        for idx, score in zip(ids[0], scores[0]):
            # faiss pads with -1 when top_k is bigger than the index
            if idx < 0:
                continue
            c = self.chunks[idx]
            results.append(SearchResult(c["chunk_id"], c["text"], c["source"], c["page"], float(score)))
        return results

    def query(self, query_text: str, top_k: int = 5) -> List[SearchResult]:
        logger.info("Querying vector store for: %r", query_text)
        return self.search(self.embedder.embed_texts([query_text]), top_k=top_k)

# Example usage
if __name__ == "__main__":
    from data_loader import load_all_documents
    logging.basicConfig(level=logging.INFO)
    docs = load_all_documents("data")
    store = FaissVectorStore("faiss_store")
    store.build_from_documents(docs)
    store.load()
    for r in store.query("What is EC2?", top_k=3):
        print(f"{r.score:.3f}  {r.source} p.{r.page}  {r.text[:80]!r}")
