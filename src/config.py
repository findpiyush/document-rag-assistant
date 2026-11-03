from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


@dataclass
class Settings:
    data_dir: Path = ROOT / "data"
    index_dir: Path = ROOT / "faiss_store"
    embedding_model: str = EMBEDDING_MODEL
    embedding_revision: str = EMBEDDING_REVISION
    chunk_size: int = 1000
    chunk_overlap: int = 200
    llm_model: str = "openai/gpt-oss-20b"
    top_k: int = 5
    # top cosine score below this means nothing relevant was retrieved.
    # on the sample corpus real questions scored 0.58-0.74, off-topic ones 0.10-0.22
    min_score: float = 0.30
