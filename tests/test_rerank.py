"""Baseline B2: strong RAG (BM25 + dense + cross-encoder) at a token budget.

No network and no model downloads: TF-IDF stands in for MiniLM and a stub plays the
cross-encoder, so the tests check the plumbing (chunks, fusion, budget, registration).
"""

from gnn_pruner.baselines import rerank as rr
from gnn_pruner.document_graph import DocumentGraph
from gnn_pruner.embeddings import TfidfEmbedder
from gnn_pruner.prompt import count_tokens
from gnn_pruner.tree import build_tree

ROOM = """# Contract data room

## Supply Agreement of ACME

### 1. Definitions

"Widgets" means the goods listed in Schedule 1. "Term" means three years.

### 2. Liability

ACME's total liability under this Agreement shall not exceed 100,000 USD.

### 9. Exceptions

Notwithstanding Section 2, ACME's liability for breach of confidentiality shall not exceed 500,000 USD.

## Lease of BETA

### 1. Rent

The tenant pays rent of 900 USD each month.

### 2. Law

This lease is governed by the laws of Texas.
"""


def room():
    return build_tree(DocumentGraph.from_text(ROOM))


class Stub:
    """Cross-encoder stand-in: scores a pair by whether the chunk holds ``word``."""

    def __init__(self, word):
        self.word, self.calls = word, 0

    def predict(self, pairs):
        self.calls += 1
        return [float(self.word in text.lower()) for _, text in pairs]


def baseline(word="notwithstanding", **kw):
    return rr.RerankBaseline(room(), TfidfEmbedder(), cross_encoder=Stub(word), cache_dir=None, **kw)


def test_chunks_stay_inside_one_chapter_and_carry_its_title():
    tree = room()
    chunks = rr.make_chunks(tree, chunk_tokens=20)
    titles = {c.title for c in tree.chapters()}
    for c in chunks:
        assert c.header.split(" / ")[0] in titles
        assert c.tokens == count_tokens(c.text)
    # every sentence is in exactly one chunk, in document order
    sentences = [s for p in tree.passages() for _, s in p.sentences]
    assert " ".join(c.text for c in chunks) == " ".join(sentences)
    rent = next(c for c in chunks if "rent of 900" in c.text)
    assert rent.header.startswith("Lease of BETA") and "liability" not in rent.text.lower()


def test_rrf_rewards_agreement_between_lists():
    assert rr.rrf([[1, 2], [3, 2]])[0] == 2          # second in both beats first in one
    assert set(rr.rrf([[1], [4]])) == {1, 4}


def test_fill_keeps_to_the_budget_and_skips_a_chunk_too_big():
    chunks = [rr.Chunk("a", "h", "x", 50), rr.Chunk("b", "h", "y", 300), rr.Chunk("c", "h", "z", 40)]
    assert rr.fill([0, 1, 2], chunks, 100) == [0, 2]
    assert rr.fill([1, 0], chunks, 400) == [1, 0]
    assert rr.fill([0], chunks, 10) == []


def test_reranker_order_decides_the_pack():
    b = baseline(chunk_tokens=20)
    q = "What is the maximum liability of ACME under the Supply Agreement of ACME?"
    order = b.rank(q, "rerank")
    assert "notwithstanding" in b.chunks[order[0]].text.lower()       # the stub put it first
    assert set(order) <= set(b.rank(q, "fused"))
    pack, level = b.ask(q, budget=40)
    text = " ".join(i.text for i in pack.items)
    assert level is None and count_tokens(text) <= 40
    assert pack.items[0].text.lower().startswith("notwithstanding")


def test_each_stage_ranks_on_its_own():
    b = baseline(chunk_tokens=20)
    q = "rent each month"
    assert "rent of 900" in b.chunks[b.rank(q, "bm25")[0]].text
    assert len(b.rank(q, "dense")) == len(b.chunks)                  # dense ranks every chunk (pool > chunks)
    stub = b.cross_encoder
    b.rank(q, "fused")
    assert stub.calls == 0                                            # only "rerank" calls the cross-encoder


def test_registered_as_a_longbench_system(monkeypatch, tmp_path):
    """``make_system("rerank", ...)`` builds the baseline; existing names are untouched."""
    from gnn_pruner import longbench_eval

    doc = tmp_path / "room.md"
    doc.write_text(ROOM)
    built = {}

    class NoDownload(rr.RerankBaseline):
        def __init__(self, path, embedder, **kw):
            super().__init__(path, embedder, cross_encoder=Stub("liability"), cache_dir=None, **kw)
            built["budget"] = self.budget

    monkeypatch.setattr(rr, "RerankBaseline", NoDownload)
    ask = longbench_eval.make_system("rerank", str(doc), TfidfEmbedder())
    pack, _ = ask("What is the liability cap of ACME?")
    assert built["budget"] == rr.COS_PACK_TOKENS and pack.items
    assert count_tokens(" ".join(i.text for i in pack.items)) <= rr.COS_PACK_TOKENS
