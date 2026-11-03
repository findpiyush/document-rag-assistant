# RAG Retrieval-Augmented Generation Pipeline

This repository contains a Python-based retrieval-augmented generation system for indexing and querying a document corpus. It loads mixed document formats, splits them into overlapping chunks, creates vector embeddings, stores them in a FAISS index, and uses a Groq-hosted language model to answer questions from the retrieved chunks, citing the file and page behind each claim.

The project uses modular coding rather than a monolithic architecture: ingestion, embedding, vector storage, and retrieval each live in dedicated modules under [src](src). That makes the codebase easy to extend for new document types, different embedding models, or alternative vector stores.

## What this project does

The core workflow is implemented across [src/data_loader.py](src/data_loader.py), [src/embedding.py](src/embedding.py), [src/vectorstore.py](src/vectorstore.py), and [src/search.py](src/search.py). It is designed for document-heavy knowledge retrieval tasks where a user asks a question and the system finds the most relevant passages before generating a concise answer.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env   # then add your Groq API key
```

Put PDF, text, Markdown or CSV files under `data/`. The PDFs used during development aren't in the repo.

## Usage

```bash
.venv/bin/python src/app.py ingest
.venv/bin/python src/app.py ask "Who created Python?" --top-k 5
```

`ingest` rebuilds the index in `faiss_store/`. `ask` prints the answer followed by the sources it cited. Add `-v` before the command to see log output.

## Tests

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

The tests swap in a hashed bag-of-words embedder and a stub LLM, so they need no network access or model downloads.

## Interesting techniques used in the code

- Document loading in [src/data_loader.py](src/data_loader.py). PDF, plain text, Markdown and CSV files go through the matching LangChain community loader, and every document keeps its source path and, for PDFs, its page number. See [LangChain document loaders](https://python.langchain.com/docs/concepts/document_loaders).
- Recursive chunking with overlap in [src/embedding.py](src/embedding.py). The project uses LangChain's recursive text splitter to break large documents into smaller passages while preserving local context. This is a standard but important technique for retrieval quality because it avoids splitting semantic units too aggressively. See [RecursiveCharacterTextSplitter](https://python.langchain.com/docs/how_to/recursive_text_splitter).
- Dense embeddings with sentence-transformers in [src/embedding.py](src/embedding.py) and [src/vectorstore.py](src/vectorstore.py). The system converts text chunks into dense vector representations using the sentence-transformers library, which is a common choice for semantic search and retrieval tasks. See [sentence-transformers](https://www.sbert.net/).
- Exact nearest-neighbour search with FAISS in [src/vectorstore.py](src/vectorstore.py). Embeddings are normalised and stored in an `IndexFlatIP`, so the inner product the index computes is cosine similarity. Chunk text and provenance sit next to the index as JSON lines in `chunks.jsonl`. See [FAISS](https://faiss.ai/).
- Grounded answers in [src/search.py](src/search.py). Retrieved chunks go to the model as numbered blocks, and the prompt tells it to answer only from them and cite blocks as [1], [2]. Each citation maps back to a file and page, and a citation to a block that was never provided gets flagged. If the best chunk scores below `min_score`, the app answers "I don't know based on the provided documents." without calling the model. See [Groq](https://console.groq.com/docs/).
- Configuration in [src/config.py](src/config.py). Paths, the embedding model and its pinned revision, chunk settings, `top_k` and `min_score` live in one `Settings` dataclass. The Groq API key comes from the `GROQ_API_KEY` environment variable, loaded from `.env` (see [.env.example](.env.example)) with [python-dotenv](https://github.com/theskumar/python-dotenv).

## Notable libraries and technologies

- [LangChain](https://www.langchain.com/) and [LangChain Community](https://python.langchain.com/docs/community): orchestration for document loading, chunking, and LLM integration.
- [sentence-transformers](https://www.sbert.net/): embedding generation for semantic similarity search.
- [FAISS](https://faiss.ai/): fast vector indexing and similarity search.
- [Groq](https://console.groq.com/docs/) and [langchain-groq](https://python.langchain.com/docs/integrations/llms/groq): model serving and LLM access for answer generation. The default model is `openai/gpt-oss-20b`.
- [pypdf](https://pypi.org/project/pypdf/): PDF parsing.
- [NumPy](https://numpy.org/): numerical array handling for embeddings and vector operations.
- [python-dotenv](https://github.com/theskumar/python-dotenv): environment variable loading.

## Project structure

```text
.
├── data/
│   ├── pdf/
│   └── text_files/
├── faiss_store/
├── notebook/
├── src/
├── tests/
├── README.md
├── requirements.txt
├── requirements-dev.txt
├── pytest.ini
└── .env.example
```

- [data](data) contains the source documents. The [data/text_files](data/text_files) folder holds plain-text samples, while [data/pdf](data/pdf) is reserved for PDF-based corpora.
- [faiss_store](faiss_store) is where [src/vectorstore.py](src/vectorstore.py) writes the FAISS index, the chunk records (`chunks.jsonl`) and `index_info.json`. It is rebuilt from `data/` and not tracked in git.
- [notebook](notebook) contains exploratory notebooks that help document the pipeline and its experiments.
- [src](src) contains the application modules for ingestion, embedding, indexing, and retrieval, plus the config and the command-line entry point in [src/app.py](src/app.py).
- [tests](tests) holds the pytest suite.
