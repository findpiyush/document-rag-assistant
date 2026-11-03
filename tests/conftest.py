import re
import zlib
from types import SimpleNamespace
import numpy as np
import pytest
from langchain_core.documents import Document
from embedding import EmbeddingPipeline
from vectorstore import FaissVectorStore


class FakeModel:
    """Hashes words into a small vector, so tests are deterministic and need no downloads."""

    dim = 64

    def get_embedding_dimension(self):
        return self.dim

    def encode(self, texts, normalize_embeddings=False, show_progress_bar=False):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                out[i, zlib.crc32(word.encode()) % self.dim] += 1.0
        if normalize_embeddings:
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            out = out / np.where(norms == 0, 1, norms)
        return out


class StubLLM:
    def __init__(self, reply="stub answer"):
        self.reply = reply
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(content=self.reply)


@pytest.fixture
def embedder():
    return EmbeddingPipeline(model_name="fake-model", revision="test", chunk_size=200,
                             chunk_overlap=40, model=FakeModel())


@pytest.fixture
def docs():
    return [
        Document("Python was created by Guido van Rossum and first released in 1991.",
                 metadata={"source": "python.txt", "page": None}),
        Document("Amazon EC2 provides resizable compute capacity in the cloud.",
                 metadata={"source": "aws.pdf", "page": 1}),
        Document("Supervised learning trains a model on labelled examples.",
                 metadata={"source": "ml.txt", "page": None}),
    ]


@pytest.fixture
def store(tmp_path, embedder, docs):
    s = FaissVectorStore(tmp_path / "index", embedder)
    s.build_from_documents(docs)
    return s
