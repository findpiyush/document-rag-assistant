import argparse
import logging
import sys
from config import Settings
from data_loader import load_all_documents
from embedding import EmbeddingPipeline
from vectorstore import FaissVectorStore
from search import RAGSearch, make_llm


def open_store(settings: Settings) -> FaissVectorStore:
    embedder = EmbeddingPipeline(settings.embedding_model, settings.embedding_revision,
                                 settings.chunk_size, settings.chunk_overlap)
    return FaissVectorStore(settings.index_dir, embedder)


def ingest(settings: Settings):
    store = open_store(settings)
    store.build_from_documents(load_all_documents(settings.data_dir))
    print(f"Indexed {len(store.chunks)} chunks into {settings.index_dir}")


def ask(settings: Settings, question: str, top_k: int):
    store = open_store(settings)
    if not store.exists():
        sys.exit(f"No index in {settings.index_dir}. Run `python src/app.py ingest` first.")
    store.load()

    rag = RAGSearch(store, make_llm(settings.llm_model), settings.min_score)
    answer = rag.answer(question, top_k=top_k)
    print(answer.text)
    if answer.cited:
        print("\nSources:")
        for r in answer.cited:
            n = answer.retrieved.index(r) + 1
            page = f", p. {r.page}" if r.page else ""
            print(f"  [{n}] {r.source}{page}  (score {r.score:.2f})")
    if answer.bad_citation:
        print("\n(warning: the answer cited a block that wasn't in the context)")


def main():
    settings = Settings()
    parser = argparse.ArgumentParser(description="Ask questions about the documents in data/.")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="build the index from the data directory")
    ask_p = sub.add_parser("ask", help="answer a question from the index")
    ask_p.add_argument("question")
    ask_p.add_argument("--top-k", type=int, default=settings.top_k)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    if args.command == "ingest":
        ingest(settings)
    else:
        ask(settings, args.question, args.top_k)


if __name__ == "__main__":
    main()
