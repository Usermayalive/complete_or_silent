"""Baseline B4: a Certify-style sufficiency reader (after Zhang & Sun, arXiv 2610.34684).

Certify asks one question before it stops reading: is what I found **sufficient** to
derive an answer? It builds a requirement set for the question, reads passages in
retrieval order, lets a judge say which requirements each passage satisfies, and runs a
Horn closure over the requirements after every accepted passage. Once the closure derives
the goal (``answer``) it stops and issues a "sufficient" certificate. If the reading
budget runs out with requirements still open, it abstains.

What it never asks is the question Complete or Silent is built on: could something
*unread* change the answer? There is no reverse index, no sweep for unlinked carve-outs,
and no precedence (nothing is ever marked superseded). This module re-implements that
stopping rule inside our pipeline so the two can be compared on the same rooms, with the
same judge and the same starting evidence.

Requirements (built from the question, no model):

    scope       the unit the question names (``route``): a sentence satisfies it when it
                sits in one of the unit's chapters, in a chapter whose title names the
                unit (a side letter, an amendment), or names the unit in its own text
    entity      a capitalised name in the question outside the unit's title ("Oduya
                Evergreenmark GmbH"): satisfied when all its words occur in the sentence
    attribute   what is asked (the remaining content words, "maximum liability"):
                satisfied when the sentence shares one of these words *and* states a value
                (a number that is not a section or amendment number). Without the value
                rule, "the limitations of liability above shall not apply to fraud" would
                count as an answer to "what is the maximum liability".

Rules (Horn clauses): ``answer <- scope, entity_1, ..., attribute``. A question with no
entity drops that atom; a question that names no unit drops ``scope``.

The judge decides relevance: ``judge(sentence_text, sentence_id) -> bool``. Only accepted
sentences can satisfy requirements. A model judge reads the text; an oracle needs the id,
because templated clauses (a precedence clause) repeat word for word across contracts.
In the benchmark script the judge is a relevance oracle that accepts exactly the gold
sentences, superseded ones included (a superseded clause covers the requirements as well
as its amendment does). Failures it shows come from the stopping rule, not from judging
relevance. The script also runs an oracle that rejects superseded clauses, as an upper
bound; that knowledge needs a defeasibility reader, which this baseline does not have.

Re-implemented from the paper's description (no official code used).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ..workers.routing import route, words

READ_BUDGET = 40          # sentences read beyond the seeds before the reader gives up (= closure MAX_ITEMS)
SUFFICIENT, ABSTAIN = "sufficient", "abstain"
GOAL = "answer"

_NAME = re.compile(r"\b[A-Z][\w&.'’-]*(?:\s+(?:[A-Z][\w&.'’-]*|of|and|&)){0,6}")
_QUESTION_WORDS = {"what", "which", "who", "whom", "when", "where", "why", "how", "does", "do", "is", "are",
                   "was", "were", "did", "can", "could", "should", "would", "will", "the", "in", "under"}
# a value: a number that is not a section / amendment / clause number
_NUMBER = re.compile(r"\d[\d,.]*")
_REF_BEFORE = re.compile(r"\b(?:section|sections|clause|article|amendment\s+no\.?|no\.|schedule|exhibit)\s*$", re.I)
_DATE = re.compile(r"\s*\(\d{4}-\d{2}-\d{2}\)\s*$")


@dataclass(frozen=True)
class Requirement:
    name: str                  # "scope", "entity:oduya evergreenmark gmbh", "attribute"
    kind: str                  # scope | entity | attribute
    words: Tuple[str, ...]     # stemmed words the check uses


@dataclass
class RequirementSet:
    question: str
    requirements: List[Requirement]
    rules: List[Tuple[Tuple[str, ...], str]]        # (body atoms, head atom)
    scope_chapters: Set[str] = field(default_factory=set)
    scope_titles: List[str] = field(default_factory=list)

    def atoms(self) -> List[str]:
        return [r.name for r in self.requirements]


@dataclass
class SufficiencyResult:
    certificate: str                                # sufficient | abstain
    evidence: List[str]                             # accepted sentence ids, in reading order
    read: int                                       # sentences read beyond the seeds
    satisfied: List[str]                            # atoms derived at the stop
    open: List[str]                                 # requirements still open (abstain)
    requirements: RequirementSet = None
    trail: List[Tuple[str, bool, List[str]]] = field(default_factory=list)   # (sid, accepted, atoms it satisfied)

    def text(self) -> str:
        if self.certificate == SUFFICIENT:
            return (f"SUFFICIENT: the requirements ({', '.join(self.satisfied)}) are covered by "
                    f"{len(self.evidence)} sentences; read {self.read} beyond the seeds.")
        return f"ABSTAIN: open requirements {', '.join(self.open)} after reading {self.read} sentences."


# ------------------------------------------------------------------ requirements

def _entities(question: str, title_words: Set[str]) -> List[Tuple[str, Tuple[str, ...]]]:
    """Capitalised names in the question that are not part of the unit's title."""
    out = []
    for m in _NAME.finditer(question):
        toks = [t for t in m.group(0).split() if t.lower() not in ("of", "and", "&")]
        while toks and toks[0].lower() in _QUESTION_WORDS:          # sentence-initial "What", "Does"
            toks = toks[1:]
        ws = tuple(w for t in toks for w in words(t))
        if not ws or set(ws) <= title_words:
            continue
        if set(ws) & title_words:                                    # a name glued to the title: keep its own words
            ws = tuple(w for w in ws if w not in title_words)
        if ws:
            out.append((" ".join(ws), ws))
    return out


def requirements(tree, question: str) -> RequirementSet:
    """Requirement set and Horn rules for ``question`` (see the module docstring)."""
    from ..certify.qualifiers import units

    r = route(tree, question)
    titles = [_DATE.sub("", re.sub(r"\s*\(\d+/\d+\)$", "", t)) for t in r.named]
    title_words = {w for t in r.named for w in words(t)}
    # a contract is read with its schedules and exhibits (they are chapters of their own)
    scope_chapters = set(r.chapters)
    for chapters in units(tree).values():
        if scope_chapters & set(chapters):
            scope_chapters |= set(chapters)
    reqs: List[Requirement] = []
    if r.chapters:
        # the shortest named title is the contract itself; "Amendment No. 1 to the ..." names it too
        core = min(titles, key=lambda t: len(words(t)))
        reqs.append(Requirement("scope", "scope", tuple(words(core))))
    entity_words: Set[str] = set()
    for name, ws in _entities(question, title_words):
        reqs.append(Requirement(f"entity:{name}", "entity", ws))
        entity_words |= set(ws)
    attr = tuple(w for w in r.content if w not in entity_words and w not in title_words)
    if attr:
        reqs.append(Requirement("attribute", "attribute", attr))
    rules = [(tuple(q.name for q in reqs), GOAL)]
    return RequirementSet(question, reqs, rules, scope_chapters, titles)


def horn_closure(facts: Iterable[str], rules: Sequence[Tuple[Tuple[str, ...], str]]) -> Set[str]:
    """Forward chaining to the fixpoint: a head joins once every atom of its body holds."""
    derived = set(facts)
    changed = True
    while changed:
        changed = False
        for body, head in rules:
            if head not in derived and all(b in derived for b in body):
                derived.add(head)
                changed = True
    return derived


def _states_value(text: str) -> bool:
    for m in _NUMBER.finditer(text):
        if not _REF_BEFORE.search(text[:m.start()]):
            return True
    return False


def _chapter_of(tree, node_id: str):
    node = tree.node(node_id)
    while node.parent not in (None, "root"):
        node = tree.node(node.parent)
    return node


class SufficiencyReader:
    """Reads sentences in retrieval order and stops as soon as the evidence is sufficient."""

    def __init__(self, tree, index=None, budget: int = READ_BUDGET):
        self.tree, self.budget = tree, budget
        self._index = index

    @property
    def index(self):
        if self._index is None:
            from ..workers.worker import SentenceIndex

            self._index = SentenceIndex(self.tree)
        return self._index

    def satisfies(self, sid: str, rs: RequirementSet) -> List[str]:
        """The requirement atoms one sentence satisfies on its own."""
        text, pid = self.tree.sentence(sid)
        ws = set(words(text))
        chapter = _chapter_of(self.tree, pid)
        chapter_words = set(words(chapter.title or ""))
        out = []
        for q in rs.requirements:
            if q.kind == "scope":
                if chapter.id in rs.scope_chapters or set(q.words) <= chapter_words or set(q.words) <= ws:
                    out.append(q.name)
            elif q.kind == "entity":
                if set(q.words) <= ws:
                    out.append(q.name)
            elif q.kind == "attribute":
                if ws & set(q.words) and _states_value(text):
                    out.append(q.name)
        return out

    def order(self, question: str, exclude: Set[str]) -> List[str]:
        """Retrieval order: every sentence of the room by BM25 on the question's words."""
        import numpy as np

        scores = self.index.bm25.scores(words(question))
        ranked = np.argsort(-scores, kind="stable")
        out = []
        for i in ranked:
            if scores[i] <= 0:
                break
            sid = self.index.ids[int(i)]
            if sid not in exclude:
                out.append(sid)
            if len(out) >= self.budget:
                break
        return out

    def run(self, question: str, judge: Callable[[str, str], bool],
            seeds: Sequence[str] = (), candidates: Optional[Sequence[str]] = None) -> SufficiencyResult:
        """``seeds``: sentence ids already accepted (the workers' findings). ``candidates``:
        the reading order (default: ``order``). Stops at the first sufficient state."""
        rs = requirements(self.tree, question)
        evidence: List[str] = []
        facts: Set[str] = set()
        trail = []
        for sid in seeds:
            evidence.append(sid)
            atoms = self.satisfies(sid, rs)
            facts |= set(atoms)
            trail.append((sid, True, atoms))
        derived = horn_closure(facts, rs.rules)
        read = 0
        if GOAL not in derived:
            queue = list(candidates) if candidates is not None else self.order(question, set(seeds))
            for sid in queue:
                if read >= self.budget:
                    break
                read += 1
                accepted = bool(judge(self.tree.sentence(sid)[0], sid))
                atoms = self.satisfies(sid, rs) if accepted else []
                trail.append((sid, accepted, atoms))
                if not accepted:
                    continue
                evidence.append(sid)
                facts |= set(atoms)
                derived = horn_closure(facts, rs.rules)
                if GOAL in derived:
                    break
        if GOAL in derived:
            return SufficiencyResult(SUFFICIENT, evidence, read, sorted(derived - {GOAL}), [], rs, trail)
        return SufficiencyResult(ABSTAIN, evidence, read, sorted(derived),
                                 [a for a in rs.atoms() if a not in derived], rs, trail)


def ask(tree, question: str, judge: Callable[[str, str], bool], seeds: Sequence[str] = (),
        budget: int = READ_BUDGET, index=None) -> SufficiencyResult:
    return SufficiencyReader(tree, index, budget).run(question, judge, seeds)
