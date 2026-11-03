import pytest
from conftest import StubLLM
from search import NO_ANSWER, RAGSearch, parse_citations


@pytest.mark.parametrize("text, expected", [
    ("Python dates from 1991 [1].", ([1], False)),
    ("Both say so [1][3].", ([1, 3], False)),
    ("Both say so [3, 1].", ([3, 1], False)),
    ("Repeated [2] and again [2].", ([2], False)),
    ("Full-width brackets 【2】.", ([2], False)),
    ("No citations here.", ([], False)),
    ("Out of range [4] and [0].", ([], True)),
    ("Mixed [1][7].", ([1], True)),
])
def test_parse_citations(text, expected):
    assert parse_citations(text, num_blocks=3) == expected


def test_low_score_skips_the_llm(store):
    llm = StubLLM()
    rag = RAGSearch(store, llm, min_score=0.99)

    answer = rag.answer("completely unrelated question about football")

    assert answer.text == NO_ANSWER
    assert llm.calls == []
    assert answer.retrieved  # retrieval still ran


def test_answer_maps_citations_to_chunks(store):
    llm = StubLLM("Guido van Rossum created it [1].")
    rag = RAGSearch(store, llm, min_score=0.0)

    answer = rag.answer("who created python", top_k=3)

    assert len(llm.calls) == 1
    prompt = llm.calls[0][1].content
    assert "[1] (python.txt)" in prompt
    assert "[2] (" in prompt and "[3] (" in prompt
    assert [c.source for c in answer.cited] == ["python.txt"]
    assert answer.bad_citation is False


def test_answer_flags_citation_outside_context(store):
    rag = RAGSearch(store, StubLLM("Made up [9]."), min_score=0.0)

    answer = rag.answer("who created python", top_k=2)

    assert answer.bad_citation is True
    assert answer.cited == []
