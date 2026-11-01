import logging
from typing import List, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
import numpy as np
from data_loader import load_all_documents

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class EmbeddingPipeline:
    def __init__(self, model_name: str = DEFAULT_MODEL, revision: str = DEFAULT_REVISION,
                 chunk_size: int = 1000, chunk_overlap: int = 200, model=None):
        self.model_name = model_name
        self.revision = revision
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        if model is None:
            # imported here so a fake model can be passed in without loading torch
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(model_name, revision=revision, model_kwargs={"use_safetensors": True})
            logger.info("Loaded embedding model %s@%s", model_name, revision[:7])
        self.model = model
        self.dimension = model.get_embedding_dimension()

    def chunk_documents(self, documents: List[Any]) -> List[Any]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(documents)

        per_source = {}
        for chunk in chunks:
            source = chunk.metadata.get("source", "")
            page = chunk.metadata.get("page")
            idx = per_source.get(source, 0)
            per_source[source] = idx + 1
            chunk.metadata["chunk_index"] = idx
            chunk.metadata["chunk_id"] = f"{source}:p{page}:{idx}" if page else f"{source}:{idx}"

        logger.info("Split %d documents into %d chunks", len(documents), len(chunks))
        return chunks

    def embed_texts(self, texts: List[str], show_progress: bool = False) -> np.ndarray:
        # unit vectors, so inner product in the index is cosine similarity
        embeddings = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=show_progress)
        return np.asarray(embeddings, dtype="float32")

    def embed_chunks(self, chunks: List[Any]) -> np.ndarray:
        texts = [chunk.page_content for chunk in chunks]
        logger.info("Embedding %d chunks", len(texts))
        return self.embed_texts(texts, show_progress=True)

# Example usage
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    docs = load_all_documents("data")
    emb_pipe = EmbeddingPipeline()
    chunks = emb_pipe.chunk_documents(docs)
    embeddings = emb_pipe.embed_chunks(chunks)
    print("Example embedding:", embeddings[0] if len(embeddings) > 0 else None)
