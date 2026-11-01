import logging
from search import RAGSearch

## Example usage

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    rag_search = RAGSearch()
    query = "What is EC2?"
    summary = rag_search.search_and_summarize(query, top_k=3)
    print("Summary:", summary)
