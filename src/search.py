import logging
import os
import re
from dataclasses import dataclass, field
from typing import List, Tuple
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage
from vectorstore import FaissVectorStore, SearchResult

load_dotenv()
logger = logging.getLogger(__name__)

NO_ANSWER = "I don't know based on the provided documents."

SYSTEM_PROMPT = f"""Answer the question using only the numbered context blocks.
Cite every block you use inline with its number, like [1] or [2][3].
If the context does not contain the answer, reply with exactly: {NO_ANSWER}"""

# matches [1], [2][3] and [1, 2]; gpt-oss sometimes writes 【1】 instead
CITATION = re.compile(r"[\[【](\d+(?:\s*,\s*\d+)*)[\]】]")


@dataclass
class Answer:
    text: str
    cited: List[SearchResult] = field(default_factory=list)
    retrieved: List[SearchResult] = field(default_factory=list)
    bad_citation: bool = False


def format_context(results: List[SearchResult]) -> str:
    blocks = []
    for i, r in enumerate(results, start=1):
        where = f"{r.source}, p. {r.page}" if r.page else r.source
        blocks.append(f"[{i}] ({where})\n{r.text}")
    return "\n\n".join(blocks)


def parse_citations(text: str, num_blocks: int) -> Tuple[List[int], bool]:
    """Block numbers cited in text, in order of first use, and whether any were out of range."""
    cited, bad = [], False
    for group in CITATION.findall(text):
        for n in (int(x) for x in group.split(",")):
            if not 1 <= n <= num_blocks:
                bad = True
            elif n not in cited:
                cited.append(n)
    return cited, bad


def make_llm(model: str, temperature: float = 0.0):
    from langchain_groq import ChatGroq
    return ChatGroq(model=model, temperature=temperature, api_key=os.getenv("GROQ_API_KEY"))


class RAGSearch:
    def __init__(self, vectorstore: FaissVectorStore, llm, min_score: float = 0.3):
        self.vectorstore = vectorstore
        self.llm = llm
        self.min_score = min_score

    def answer(self, query: str, top_k: int = 5) -> Answer:
        retrieved = self.vectorstore.query(query, top_k=top_k)
        if not retrieved or retrieved[0].score < self.min_score:
            logger.info("Best score below %.2f, skipping the LLM", self.min_score)
            return Answer(NO_ANSWER, retrieved=retrieved)

        messages = [
            SystemMessage(SYSTEM_PROMPT),
            HumanMessage(f"Context:\n{format_context(retrieved)}\n\nQuestion: {query}"),
        ]
        text = self.llm.invoke(messages).content.strip()
        numbers, bad = parse_citations(text, len(retrieved))
        return Answer(text, [retrieved[n - 1] for n in numbers], retrieved, bad)
