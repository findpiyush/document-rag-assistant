import logging
import os
from dotenv import load_dotenv
from embedding import EmbeddingPipeline, DEFAULT_MODEL
from vectorstore import FaissVectorStore
from langchain_groq import ChatGroq

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
logger = logging.getLogger(__name__)

class RAGSearch:
    def __init__(self, persist_dir="faiss_store", embedding_model=DEFAULT_MODEL,
                 llm_model="llama-3.1-8b-instant", groq_api_key=None):
        if groq_api_key is None:
            groq_api_key = os.getenv("GROQ_API_KEY")

        self.vectorstore = FaissVectorStore(persist_dir, EmbeddingPipeline(model_name=embedding_model))
        # Load or build vectorstore
        if not self.vectorstore.exists():
            from data_loader import load_all_documents
            docs = load_all_documents("data")
            self.vectorstore.build_from_documents(docs)
        else:
            self.vectorstore.load()
        self.llm = ChatGroq(groq_api_key=groq_api_key, model_name=llm_model)
        logger.info("Groq LLM initialized: %s", llm_model)

    def search_and_summarize(self, query: str, top_k: int = 5) -> str:
        results = self.vectorstore.query(query, top_k=top_k)
        texts = [r.text for r in results]
        context = "\n\n".join(texts)
        if not context:
            return "No relevant documents found."
        prompt = f"""Summarize the following context for the query: '{query}'\n\nContext:\n{context}\n\nSummary:"""
        response = self.llm.invoke([prompt])
        return response.content

# Example usage
if __name__ == "__main__":
    rag_search = RAGSearch()
    query = "how to create a store image task?"
    summary = rag_search.search_and_summarize(query, top_k=3)
    print("Summary:", summary)