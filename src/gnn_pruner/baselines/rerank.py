"""Baseline B2: strong RAG (BM25 + dense + cross-encoder reranker) at the CoS budget.

The question a reviewer asks first: "is your system better than a good retriever with a
reranker, given the same number of evidence tokens?" This module is that retriever. It
reads no answers; the benchmark scores the pack it would send.

Pipeline, per question:

1. **Chunks.** Consecutive sentences of one chapter, about ``CHUNK_TOKENS`` each (a chunk
   ends at a passage boundary once it is half full, so clauses mostly stay whole). Every
   chunk carries a header, "chapter / section", so a question that names a contract can
   match it. Chunks never cross chapters.
2. **Candidates.** BM25 top ``POOL`` and dense (MiniLM cosine) top ``POOL``, fused by
   reciprocal rank (RRF, k = 60). The best ``RERANK_K`` fused chunks go on.
3. **Rerank.** A cross-encoder (``cross-encoder/ms-marco-MiniLM-L-6-v2``) scores each
   (question, header + chunk) pair.
4. **Pack.** Chunks in reranked order, added while they fit the token budget (one that
   does not fit is skipped, the next is tried).

Budget: ``COS_PACK_TOKENS`` = 400, the rounded mean pack of Complete or Silent on traps2 S
(395 tokens over 30 questions, ``workers_certify`` with gemini-3.5-flash-lite, read from
its run file on 2026-11-28). Callers can pass any budget, or one per question.

``rank(question, mode)`` also exposes the stages one by one ("bm25", "dense", "fused",
"rerank") so the script ``scripts/baseline_rerank.py`` can say what each stage adds.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..index import BM25, tokenize
from ..prompt import count_tokens

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CACHE = ROOT / "data" / "longbench" / "cache"
CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
COS_PACK_TOKENS = 400
CHUNK_TOKENS = 128
POOL = 100          # candidates taken from each of BM25 and dense
RERANK_K = 50       # fused candidates the cross-encoder reads
RRF_K = 60
MODES = ("bm25", "dense", "fused", "rerank")


@dataclass
class Chunk:
    node_id: str          # first passage of the chunk
    header: str           # "chapter / section"
    text: str
    tokens: int

    @property
    def indexed(self) -> str:
        """What BM25, the embedder and the cross-encoder see: header, then text."""
        return f"{self.header}: {self.text}"


def make_chunks(tree, chunk_tokens: int = CHUNK_TOKENS) -> List[Chunk]:
    """Sentence-packed chunks, one chapter at a time (see the module docstring)."""
    out: List[Chunk] = []
    for ch in tree.chapters():
        buf: List[str] = []
        used, first, last_passage = 0, None, None
        for p in tree.passages(ch.id):
            for _, sent in p.sentences:
                t = count_tokens(sent)
                new_passage = p.id != last_passage
                full = buf and (used + t > chunk_tokens or (new_passage and used >= chunk_tokens // 2))
                if full:
                    out.append(_chunk(tree, first, buf))
                    buf, used = [], 0
                if not buf:
                    first = p.id
                buf.append(sent)
                used += t
                last_passage = p.id
        if buf:
            out.append(_chunk(tree, first, buf))
    return out


def _chunk(tree, first: str, sentences: List[str]) -> Chunk:
    text = " ".join(sentences)
    return Chunk(first, " / ".join(tree.path(first)[:2]), text, count_tokens(text))


def rrf(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> List[int]:
    """Reciprocal rank fusion: each list adds 1 / (k + rank) to its items; best first.
    Ties keep the order of first appearance (deterministic)."""
    score: Dict[int, float] = {}
    for ranking in rankings:
        for r, i in enumerate(ranking):
            score[i] = score.get(i, 0.0) + 1.0 / (k + r + 1)
    return sorted(score, key=lambda i: -score[i])


def fill(order: Sequence[int], chunks: Sequence[Chunk], budget: int) -> List[int]:
    """Chunks in ``order`` while they fit ``budget`` tokens; a chunk too big is skipped."""
    out, used = [], 0
    for i in order:
        if used + chunks[i].tokens <= budget:
            out.append(i)
            used += chunks[i].tokens
    return out


class RerankBaseline:
    """BM25 + dense + cross-encoder over header-prefixed chunks; packs to a token budget.

    ``embedder``: anything with ``encode`` / ``encode_query`` (MiniLM in the benchmark).
    ``cross_encoder``: a model name, or any object with ``predict(pairs) -> scores``
    (tests pass a stub). Chunk vectors are cached on disk when the embedder is
    cacheable and ``cache_dir`` is set."""

    def __init__(self, path_or_tree, embedder, budget: int = COS_PACK_TOKENS, chunk_tokens: int = CHUNK_TOKENS,
                 cross_encoder=CROSS_ENCODER, pool: int = POOL, rerank_k: int = RERANK_K,
                 cache_dir: Optional[Path] = DEFAULT_CACHE):
        if isinstance(path_or_tree, (str, Path)):
            from ..tree import tree_from_file

            tree = tree_from_file(str(path_or_tree))
        else:
            tree = path_or_tree
        self.tree, self.embedder, self.budget = tree, embedder, budget
        self.pool, self.rerank_k = pool, rerank_k
        self.chunks = make_chunks(tree, chunk_tokens)
        texts = [c.indexed for c in self.chunks]
        self.bm25 = BM25([tokenize(t) for t in texts])
        embedder.fit(texts)
        self.vecs = self._vectors(texts, cache_dir)
        if isinstance(cross_encoder, str):
            from sentence_transformers import CrossEncoder

            cross_encoder = CrossEncoder(cross_encoder)
        self.cross_encoder = cross_encoder

    def _vectors(self, texts: List[str], cache_dir: Optional[Path]) -> np.ndarray:
        name = getattr(self.embedder, "name", None) or type(self.embedder).__name__
        cache = None
        if cache_dir is not None and getattr(self.embedder, "cacheable", False):
            key = hashlib.sha256(("\n".join(texts) + name).encode()).hexdigest()[:16]
            cache = Path(cache_dir) / f"rerank-{key}.npy"
            if cache.exists():
                vecs = np.load(cache)
                return vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
        vecs = np.asarray(self.embedder.encode(texts), dtype=np.float32)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, vecs)
        return vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)

    # ------------------------------------------------------------- stages

    def _bm25(self, question: str) -> List[int]:
        s = self.bm25.scores(tokenize(question))
        top = np.argsort(-s, kind="stable")[: self.pool]
        return [int(i) for i in top if s[i] > 0]

    def _dense(self, question: str) -> List[int]:
        q = np.asarray(self.embedder.encode_query(question), dtype=np.float32).reshape(-1)
        q = q / max(float(np.linalg.norm(q)), 1e-9)
        return [int(i) for i in np.argsort(-(self.vecs @ q), kind="stable")[: self.pool]]

    def rank(self, question: str, mode: str = "rerank") -> List[int]:
        """Chunk indices, best first, after the stage named by ``mode``."""
        if mode == "bm25":
            return self._bm25(question)
        if mode == "dense":
            return self._dense(question)
        fused = rrf([self._bm25(question), self._dense(question)])
        if mode == "fused":
            return fused
        if mode != "rerank":
            raise ValueError(mode)
        cands = fused[: self.rerank_k]
        if not cands:
            return []
        scores = np.asarray(self.cross_encoder.predict([(question, self.chunks[i].indexed) for i in cands]),
                            dtype=np.float32).reshape(-1)
        return [cands[j] for j in np.argsort(-scores, kind="stable")]

    def pack_ids(self, question: str, budget: Optional[int] = None, mode: str = "rerank") -> List[int]:
        return fill(self.rank(question, mode), self.chunks, self.budget if budget is None else budget)

    def ask(self, question: str, budget: Optional[int] = None, mode: str = "rerank"):
        """question -> (EvidencePack, None): the longbench_eval system interface."""
        from ..evidence import EvidenceItem, EvidencePack

        items = [EvidenceItem(f"E{n + 1}", self.chunks[i].node_id, "retrieved", self.chunks[i].header,
                              self.chunks[i].text, 0.0, 0, 0)
                 for n, i in enumerate(self.pack_ids(question, budget, mode))]
        return EvidencePack(question, "unknown", items=items), None
