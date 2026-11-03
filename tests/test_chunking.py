from langchain_core.documents import Document


def long_doc(source, page=None):
    text = " ".join(f"word{i}" for i in range(150))
    return Document(text, metadata={"source": source, "page": page})


def test_chunk_ids_are_stable_across_runs(embedder):
    first = [c.metadata["chunk_id"] for c in embedder.chunk_documents([long_doc("a.txt")])]
    second = [c.metadata["chunk_id"] for c in embedder.chunk_documents([long_doc("a.txt")])]

    assert first == second
    assert len(set(first)) == len(first)


def test_chunk_index_restarts_per_source(embedder):
    chunks = embedder.chunk_documents([long_doc("a.txt"), long_doc("b.pdf", page=3)])

    a = [c.metadata["chunk_index"] for c in chunks if c.metadata["source"] == "a.txt"]
    b = [c for c in chunks if c.metadata["source"] == "b.pdf"]

    assert a == list(range(len(a)))
    assert [c.metadata["chunk_index"] for c in b] == list(range(len(b)))
    assert b[0].metadata["chunk_id"] == "b.pdf:p3:0"


def test_consecutive_chunks_overlap(embedder):
    chunks = embedder.chunk_documents([long_doc("a.txt")])
    assert len(chunks) > 1

    for prev, nxt in zip(chunks, chunks[1:]):
        first_word = nxt.page_content.split()[0]
        assert first_word in prev.page_content.split()
