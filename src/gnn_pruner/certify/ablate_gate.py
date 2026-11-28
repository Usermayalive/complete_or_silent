"""RQ5 gate-level ablations A4 and A5, measured without any model call.

The gate decides which chapters a question's workers read. These ablations ask how good
that decision is when a part of the calibration is taken away, using the benchmark's real
gold (CUAD lawyer spans, planted facts, trap clauses) instead of a model's answers.

**A4: canaries -> fixed k.** Without calibration the gate opens the scope's fixed k
(``workers.orchestrator.SCOPES``: 3 chapters for a one-fact question), and a second round
of k more when widening runs. We measure the real miss rate at that k and set it against
the miss rate a certificate would state (1 - alpha), next to the calibrated k(alpha).

**A5: mutation canaries -> template canaries.** Our canaries are the document's own
sentences with numbers and names changed (``canaries.make_canaries``), plus real CUAD
clauses for clause-type questions (``type_canaries``). The naive alternative is a fixed
set of templated sentences that state an invented fact ("The pier licence held by Varnik
Tolhurst carries registration number RC-4821."), as in needle-in-a-haystack tests. They
are planted the same way (hidden copy, random chapter of a random unit) and looked up
two ways:

    question   the words of the templated question, which name the invented fact
               (what a needle test does)
    common     the canary's most common words (``QUERY_SHARE``), the same rule as the
               mutation canaries. The text differs, and so does placement: a template
               canary has no source sentence, so it goes in a random chapter of the
               room (as type canaries do), while a mutation canary stays in its source's
               unit with the source blanked

**Real ranks.** For each benchmark question with gold, the gold chapter's rank under the
gate's lexical signal (each chapter's best BM25 sentence for the question's content words,
title words removed by routing). Ties count against the question, as for canaries. Two
views:

    room       every question treated as naming no unit: rank among all chapters
               (the RQ1 protocol in docs/READINGS.md)
    deployed   as the system routes it: a named unit of <= 6 chapters is opened whole
               (k plays no part), a larger named unit is ranked within itself (unit
               table), an unnamed question uses the room table

Trap questions count only the base clause's chapter (``gold_evidence[0]``): the gate has
to reach the clause the question asks about; the exceptions are closure's job (A1-A3).
CUAD and planted-fact questions count every gold chapter (the rank is the worst one).
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .canaries import (ALPHAS, BATCH, QUERY_SHARE, Calibration, Canary, ClassCalibration, _class_calibration,
                       _rank_batch, clopper_pearson_upper, unit_map, words)
from .plan import CANARY_CLASS, NAMED_AS_FILTER, classify_question

# ------------------------------------------------------------ template canaries (A5)

# (sentence, question). Invented facts in fixed wording, unlike anything a contract says.
TEMPLATES = [
    ("The {thing} licence held by {name} carries registration number {code}.",
     "What registration number does the {thing} licence held by {name} carry?"),
    ("{name} shall receive a retention bonus of {amount} on completion of the {thing} project.",
     "What retention bonus does {name} receive on completion of the {thing} project?"),
    ("The {thing} records are kept in a locked vault in {place} under the care of {name}.",
     "Where are the {thing} records kept, and who looks after them?"),
    ("A late fee of {amount} applies to every overdue {thing} invoice addressed to {name}.",
     "What late fee applies to an overdue {thing} invoice addressed to {name}?"),
    ("{name} is appointed sole inspector of the {thing} facility for a term of {n} months.",
     "Who is appointed inspector of the {thing} facility, and for how long?"),
    ("All {thing} samples must be shipped to {name} at the depot in {place} within {n} days.",
     "Where and within how many days must the {thing} samples be shipped?"),
]
THINGS = ["pier", "orchard", "foundry", "aqueduct", "windmill", "quarry", "tannery", "ropewalk"]
PLACES = ["Valmora", "Kesterby", "Ulvenhal", "Dorrowgate", "Pellinore", "Ashcombe"]
_SYLLABLES = ["var", "nik", "tol", "hurst", "bel", "dra", "mos", "quen", "ril", "tav", "or", "lin", "esk", "pom"]


def invented_name(rng: random.Random) -> str:
    """A person's name made of syllables, so it is (almost surely) in no document."""
    part = lambda k: "".join(rng.choice(_SYLLABLES) for _ in range(k)).capitalize()
    return f"{part(2)} {part(3)}"


def template_canaries(tree, n: int, rng: random.Random, index, query: str = "question") -> List[Canary]:
    """``n`` templated canaries, each in a random chapter of a random unit (as type canaries
    are planted). ``query``: "question" (the templated question's words) or "common" (the
    canary's lowest-IDF ``QUERY_SHARE`` of content words, the mutation canaries' rule)."""
    if query not in ("question", "common"):
        raise ValueError(f"query must be 'question' or 'common', not {query!r}")
    chapters = [c.id for c in tree.chapters() if c.role != "contents"]
    units_of = unit_map(tree)
    idf, vocab = index.bm25.idf, index.bm25.vocab
    out: List[Canary] = []
    for _ in range(n):
        sentence, question = rng.choice(TEMPLATES)
        v = {"name": invented_name(rng), "thing": rng.choice(THINGS), "place": rng.choice(PLACES),
             "code": f"RC-{rng.randint(1000, 9999)}", "amount": f"{rng.randint(120, 980)} USD",
             "n": str(rng.randint(13, 97))}
        text = sentence.format(**v)
        if query == "question":
            terms = list(dict.fromkeys(words(question.format(**v))))
        else:
            content = [w for w in dict.fromkeys(words(text)) if not any(ch.isdigit() for ch in w)]
            size = max(2, round(len(content) * QUERY_SHARE))
            terms = sorted(content, key=lambda w: idf[vocab[w]] if w in vocab else float("inf"))[:size]
        ch = rng.choice(chapters)
        unit = [c for c in units_of.get(ch, [ch]) if c in chapters] or [ch]
        out.append(Canary(text, "", ch, "template", terms, unit))
    return out


def rank_tables(index, canaries: List[Canary], alphas: Sequence[float] = ALPHAS) -> Dict[str, ClassCalibration]:
    """Plant ``canaries`` in hidden copies (``canaries._rank_batch``, batches of ``BATCH``)
    and build one room table and one unit table from their ranks."""
    for start in range(0, len(canaries), BATCH):
        _rank_batch(index, canaries[start:start + BATCH])
    chapters = len(index.chapter_names)
    return {"room": _class_calibration([c.rank for c in canaries], alphas, chapters),
            "unit": _class_calibration([c.rank_in_unit for c in canaries], alphas, chapters)}


# ---------------------------------------------------------------- real gold ranks

@dataclass
class RealQuestion:
    id: str
    kind: str
    question: str
    qclass: str                    # certify.plan.classify_question
    scope: str                     # workers.routing.scope
    basis: str                     # deployed basis: named | unit | room
    gold: List[str]                # gold chapters the gate must open
    room_rank: int                 # worst gold rank among every chapter (1 = first)
    named: List[str] = field(default_factory=list)
    within_rank: Optional[int] = None   # basis "unit": worst gold rank among the named chapters


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def sentence_chapters(index) -> Dict[str, List[str]]:
    """Normalised sentence text -> the chapters it occurs in (for exact gold lookup)."""
    out: Dict[str, List[str]] = {}
    for t, c in zip(index.texts, index.chapter_of):
        out.setdefault(_norm(t), []).append(c)
    return out


def gold_chapter(index, text: str, allowed: Optional[set], exact_map: Optional[Dict] = None) -> Optional[str]:
    """The chapter holding a gold text: an exact sentence match first (inside ``allowed``
    when one is there), else the best BM25 sentence inside ``allowed``."""
    exact = (exact_map if exact_map is not None else sentence_chapters(index)).get(_norm(text), [])
    if exact:
        inside = [c for c in exact if allowed is None or c in allowed]
        return (inside or exact)[0]
    exclude = set(index.chapter_names) - allowed if allowed else set()
    return index.best_chapter(text, exclude=exclude)


def _unit_chapters(tree, title: Optional[str]) -> set:
    if not title:
        return set()
    return {c.id for c in tree.chapters()
            if re.sub(r"\s*\(\d+/\d+\)$", "", c.title) == title and c.role != "contents"}


def real_questions(tree, index, cases) -> List[RealQuestion]:
    """Every case with gold evidence, with its gold chapters and their lexical ranks.
    Cases whose gold cannot be located are left out (not counted as found)."""
    from ..workers.routing import route, scope

    names = index.chapter_names
    pos = {c: i for i, c in enumerate(names)}
    exact_map = sentence_chapters(index)
    out: List[RealQuestion] = []
    for case in cases:
        if not case.gold_evidence:
            continue
        r = route(tree, case.question)
        allowed = set(r.chapters) | _unit_chapters(tree, case.tags.get("unit")) or None
        family = case.tags.get("family", "")
        texts = case.gold_evidence[:1] if family.startswith("traps") else case.gold_evidence
        gold = list(dict.fromkeys(g for g in (gold_chapter(index, t, allowed, exact_map) for t in texts) if g))
        if not gold:
            continue
        terms = r.content or words(case.question)
        best = index.best_per_chapter(terms)
        vec = np.array([best.get(c, 0.0) for c in names], dtype=np.float32)
        room_rank = max(int((vec >= vec[pos[g]]).sum()) for g in gold)
        named = list(r.chapters)
        if named and len(named) <= NAMED_AS_FILTER:
            basis, within = "named", None
        elif named:
            basis = "unit"
            sub = np.array([best.get(c, 0.0) for c in named], dtype=np.float32)
            ranks = [int((sub >= best.get(g, 0.0)).sum()) if g in named else len(named) + 1 for g in gold]
            within = max(ranks)
        else:
            basis, within = "room", None
        out.append(RealQuestion(case.id, case.tags.get("kind", ""), case.question,
                                classify_question(case.question), scope(case.question), basis, gold,
                                room_rank, named, within))
    return out


# ----------------------------------------------------------------- outcome rows

@dataclass
class Row:
    label: str
    stated: Optional[float]        # miss rate the certificate would state (1 - alpha); None: no claim
    opened: float                  # mean chapters opened per question
    misses: int
    n: int
    k: str = ""                    # the k used (a number, or "per class" / "per scope")

    @property
    def rate(self) -> float:
        return self.misses / self.n if self.n else 0.0

    @property
    def upper(self) -> float:
        return clopper_pearson_upper(self.misses, self.n)

    @property
    def lower(self) -> float:
        return clopper_pearson_lower(self.misses, self.n)


def clopper_pearson_lower(misses: int, n: int, confidence: float = 0.95) -> float:
    """One-sided exact lower bound on a rate. Above the stated miss rate means the
    statement is too optimistic at this confidence (not just unlucky)."""
    if n == 0 or misses == 0:
        return 0.0
    from scipy.stats import beta

    return float(beta.ppf(1 - confidence, misses, n - misses + 1))


def outcome(questions: Sequence[RealQuestion], k_of: Callable[[RealQuestion, str], int], view: str,
            total_chapters: int) -> tuple:
    """(misses, n, mean chapters opened) when each question opens ``k_of(question, table)``
    chapters. ``view`` "room": every question ranked in the whole room (table "room").
    ``view`` "deployed": named units opened whole, larger named units ranked within
    (table "unit"), the rest in the room."""
    misses, opened = 0, []
    for q in questions:
        if view == "room":
            k = min(k_of(q, "room"), total_chapters)
            misses += q.room_rank > k
            opened.append(k)
        elif q.basis == "named":
            misses += not set(q.gold) <= set(q.named)
            opened.append(len(q.named))
        elif q.basis == "unit":
            k = min(k_of(q, "unit"), len(q.named))
            misses += q.within_rank > k
            opened.append(k)
        else:
            k = min(k_of(q, "room"), total_chapters)
            misses += q.room_rank > k
            opened.append(k)
    return misses, len(questions), (float(np.mean(opened)) if opened else 0.0)


def fixed_k(widen: bool = False) -> Callable[[RealQuestion, str], int]:
    """A4: the scope's fixed k (round 1), or 2k with the widening round."""
    from ..workers.orchestrator import SCOPES

    return lambda q, table: SCOPES[q.scope]["k"] * (2 if widen else 1)


def calibrated_k(calibration: Calibration, alpha: float) -> Callable[[RealQuestion, str], int]:
    """The system's k: the question class's canary table (``plan.CANARY_CLASS``)."""
    return lambda q, table: calibration.k(alpha, CANARY_CLASS[q.qclass], table)


def table_k(tables: Dict[str, ClassCalibration], alpha: float) -> Callable[[RealQuestion, str], int]:
    """One canary table for every question class (A5: compare canary designs)."""
    return lambda q, table: tables[table].k[str(alpha)]


def a4_rows(questions: Sequence[RealQuestion], calibration: Calibration, view: str,
            total_chapters: int, alphas: Sequence[float] = ALPHAS) -> List[Row]:
    rows = []
    for label, fn in (("fixed k (round 1)", fixed_k()), ("fixed k + widening (2k)", fixed_k(True))):
        m, n, opened = outcome(questions, fn, view, total_chapters)
        rows.append(Row(label, None, opened, m, n, "per scope"))
    for a in alphas:
        m, n, opened = outcome(questions, calibrated_k(calibration, a), view, total_chapters)
        rows.append(Row(f"calibrated, alpha {a}", round(1 - a, 4), opened, m, n, "per class"))
    return rows


def designs(calibration: Calibration, template_q: Dict[str, ClassCalibration],
            template_c: Dict[str, ClassCalibration]) -> Dict[str, Dict[str, ClassCalibration]]:
    """Canary designs compared in A5, each as {"room": table, "unit": table}."""
    out = {"mutation (own sentences)": {t: calibration.tables[t]["all"] for t in ("room", "unit")}}
    if "type" in calibration.tables["room"]:
        out["type (real CUAD clauses)"] = {t: calibration.tables[t]["type"] for t in ("room", "unit")}
    out["template, question words"] = template_q
    out["template, common words"] = template_c
    return out
