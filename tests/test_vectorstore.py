import json
import pytest
from vectorstore import FaissVectorStore


def test_save_and_load_round_trip(store, embedder):
    before = store.query("who created python", top_k=3)

    reloaded = FaissVectorStore(store.persist_dir, embedder)
    reloaded.load()
    after = reloaded.query("who created python", top_k=3)

    assert after == before
    assert after[0].source == "python.txt"


def test_results_keep_provenance(store):
    top = store.query("EC2 compute capacity", top_k=1)[0]

    assert top.source == "aws.pdf"
    assert top.page == 1
    assert top.chunk_id == "aws.pdf:p1:0"


def test_top_k_larger_than_index(store):
    results = store.query("anything", top_k=50)

    assert len(results) == len(store.chunks) == 3
    assert len({r.chunk_id for r in results}) == 3
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)


@pytest.mark.parametrize("field, value", [("embedding_model", "some-other-model"), ("dimension", 384)])
def test_load_rejects_mismatched_index(store, embedder, field, value):
    info_path = store.persist_dir / "index_info.json"
    info = json.loads(info_path.read_text())
    info[field] = value
    info_path.write_text(json.dumps(info))

    with pytest.raises(ValueError, match="Rebuild"):
        FaissVectorStore(store.persist_dir, embedder).load()
