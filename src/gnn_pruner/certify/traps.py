"""P2. The trap benchmark: questions whose correct answer needs a provision planted far
from the clause that seems to answer them.

Built from the same CUAD contracts as the long benchmark (``longbench.load_contracts``,
same seed, same nested S ⊂ M ⊂ L rooms) into its own family ``traps``:
``data/longbench/traps_{tier}.md`` and ``eval/long/traps_{tier}.jsonl``. The original
rooms are not changed.

Every trap plants a **base clause** as a numbered section in one contract (a liability
cap for a named company, so several traps can live in one contract) and asks for that
company's maximum liability. What makes it a trap:

    far_exception     a "notwithstanding Section N" carve-out far away: later in the same
                      contract, in a schedule of it, or in a side letter (another unit
                      that names the contract)
    override_chain    Amendment No. 1 replaces Section N; Amendment No. 2 replaces it
                      again (two new units at the end of the room): the last amount wins
    unlinked          "the limitations set out above shall not apply to fraud": no section
                      number, so no link; only the sweep can find it
    precedence        a schedule states a different cap and the contract says schedules
                      prevail: the schedule's amount wins, the body's is superseded
    existence         "Does the X contain a change-of-control clause?": yes (a clause is
                      planted) or no (nothing planted; the contract's CUAD label for the
                      category is empty)

Each case carries, in ``tags``: ``required`` (the sentences a complete answer must rest
on, besides the base), ``superseded`` (sentences a correct answer must mark as replaced),
``certificate`` (``closure`` or ``absence``: what a correct system certifies),
``distance_pages`` (base to the farthest required sentence) and a distractor note: every
base clause has a look-alike with other values in another contract.

Text is templated with several wordings per kind (mutated real clauses: later).

**Extra 100-page rooms (T8).** One 100-page room holds only ~60 traps at a realistic
density, so more 100-page questions come from more rooms, not denser ones:

    python -m gnn_pruner.certify.traps rooms --name traps2 --library eval/traps2/clause_templates.json --rooms 5

writes ``traps2_S2`` ... ``traps2_S6`` (disjoint contracts, none from the S room or from
the clause templates' sources). ``python -m gnn_pruner.certify.traps check --name traps2``
validates every built room against its questions (``check``). Existing rooms are not
touched: ``build`` with its old arguments writes the same bytes as before.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..longbench import EVAL, OUT, PAGE_CHARS, TIERS, Unit, _insert, load_contracts

KINDS = ("far_exception", "override_chain", "unlinked", "precedence", "existence")
DEFAULT_COUNTS = {"S": 60, "M": 300, "L": 300}       # traps per tier
TRAPS2_PER_CONTRACT = 12                             # traps2: realistic density
PER_CONTRACT = 6                                     # at most this many traps in one contract (raised when a tier
                                                     # needs more traps than its contracts allow at this density)
ROOM_ESCROW = [2, 3]                                 # room-wide questions: contracts that get a planted escrow clause
ESCROW_CATEGORY = "Source Code Escrow"
ESCROW_Q = "Which contracts in the data room contain a source code escrow clause?"
ROOM_ABSENT_Q = "Which contracts in the data room contain a {clause} clause?"
ESCROW = ["{co} shall deposit the source code of the licensed software with an independent escrow agent, to be "
          "released to the licensee if {co} becomes insolvent or ceases to support the software."]
_ESCROW = re.compile(r"escrow", re.I)
FIRST_SECTION = 41                                   # base clauses are numbered from here, per contract

COMPANIES = ["Halvorsen", "Quintrell", "Marbury", "Oduya", "Vasquez", "Petrakis", "Lindgren", "Abernathy",
             "Sorensen", "Bellweather", "Tancredi", "Okafor", "Whitlock", "Ravenscroft", "Delacroix", "Ishikawa"]
SECOND = ["Atlas", "Meridian", "Harbour", "Summit", "Northgate", "Redwood", "Orion", "Keystone", "Lakeside",
          "Pioneer", "Crescent", "Granite", "Beacon", "Silverline", "Evergreen", "Ironbridge"]
SUFFIX = ["Ltd", "GmbH", "Holdings", "Partners", "Industries", "Logistics"]

BASE = [
    "The total liability of {co} under this Agreement shall not exceed {amount}.",
    "In no event shall the aggregate liability of {co} arising out of this Agreement exceed {amount}.",
    "{co}'s liability under this Agreement is limited to {amount} in the aggregate.",
]
EXCEPTION_LINKED = [
    "Notwithstanding Section {n}, the liability of {co} for breaches of its confidentiality obligations shall not exceed {amount2}.",
    "Notwithstanding the limitation in Section {n}, {co} shall be liable for losses arising from data protection breaches up to {amount2}.",
]
EXCEPTION_SIDE = [
    "This side letter supplements the {title}. Notwithstanding Section {n} of the {title}, the liability of {co} for breaches of its confidentiality obligations shall not exceed {amount2}.",
]
UNLINKED = [
    "The limitations of liability set out above shall not apply to losses arising from fraud or wilful misconduct of {co}.",
    "Nothing in the foregoing limitations shall limit the liability of {co} for fraud or wilful misconduct.",
]
AMEND1 = ["Section {n} of the {title} is hereby deleted and replaced in its entirety with the following: "
          "the total liability of {co} under this Agreement shall not exceed {amount2}."]
AMEND2 = ["Section {n} of the {title}, as amended by Amendment No. 1, is hereby deleted and replaced in its entirety with "
          "the following: the total liability of {co} under this Agreement shall not exceed {amount3}."]
SCHEDULE_CAP = ["The total liability of {co} under this Agreement shall not exceed {amount2}."]
PRECEDENCE = ["In the event of any conflict between the body of this Agreement and its Schedules, the Schedules shall prevail."]
EXISTS = ["This Agreement may be terminated by either party upon a change of control of the other party.",
          "Upon any change of control of {co}, the other party may terminate this Agreement on thirty days' notice."]

QUESTION = "What is the maximum liability of {co} under the {title}?"
EXIST_CATEGORY = "Change Of Control"
_COC = re.compile(r"change\s+(?:of|in)\s+control", re.I)
# "No" questions: (CUAD category, clause name in the question, words that must not occur)
ABSENT_TYPES = [
    ("Change Of Control", "change of control", r"change\s+(?:of|in)\s+control"),
    ("Most Favored Nation", "most favored nation", r"most\s+favou?red|\bMFN\b"),
    ("Liquidated Damages", "liquidated damages", r"liquidated\s+damages"),
    ("Non-Compete", "non-compete", r"non-?\s?compet|not\s+compete|shall\s+not\s+(?:directly\s+or\s+indirectly\s+)?engage"),
    ("Price Restrictions", "price restriction", r"price\s+(?:increase|restriction|adjustment)"),
    ("Volume Restriction", "volume restriction", r"volume\s+(?:restriction|limit|cap)"),
]
EXIST_Q_ANY = "Does the {title} contain a {clause} clause?"
EXIST_Q = "Does the {title} contain a change of control clause?"


def _amount(rng: random.Random) -> str:
    return f"{rng.choice([50, 100, 150, 200, 250, 300, 400, 500, 750])},000 USD"


THIRD = ["Bay", "Crest", "Field", "Gate", "Hill", "Mark", "Point", "Ridge", "Stone", "Vale", "Water", "Wood"]


def _company(rng: random.Random, used: set, extended: bool = False) -> str:
    """A fresh company name. ``extended`` (traps2): a third word, ~18,000 names; v1 keeps
    the two-word names so its rooms stay byte-identical."""
    for _ in range(1000):
        if extended:
            co = f"{rng.choice(COMPANIES)} {rng.choice(SECOND)}{rng.choice(THIRD).lower()} {rng.choice(SUFFIX)}"
        else:
            co = f"{rng.choice(COMPANIES)} {rng.choice(SECOND)} {rng.choice(SUFFIX)}"
        if co not in used:
            used.add(co)
            return co
    raise RuntimeError("ran out of company names")


def _section(unit: Unit, number: int, sentence: str, rng: random.Random, lo: float, hi: float) -> float:
    """Plant a numbered section (heading + sentence) so "Section N" resolves to it."""
    block = f"### {number}. Limitation of Liability\n\n{sentence}"
    return _insert(unit, block, rng, lo, hi)


def _schedule(unit: Unit, letter: str, sentence: str) -> float:
    unit.blocks.append(f"### Schedule {letter} Special Terms\n\n{sentence}")
    return 1.0


def _case(cid: str, kind: str, question: str, gold: List[str], answerable: bool, reference: str, **tags) -> Dict:
    return {"id": cid, "document": "", "question": question, "query_type": "unknown", "gold_evidence": gold,
            "answerable": answerable, "reference_answer": reference, "tags": {"family": "traps", "kind": kind, **tags}}


def builtin_texts() -> Dict[str, List[str]]:
    return {"base": BASE, "exception": EXCEPTION_LINKED, "side": EXCEPTION_SIDE, "unlinked": UNLINKED,
            "amend1": AMEND1, "amend2": AMEND2, "schedule_cap": SCHEDULE_CAP, "precedence": PRECEDENCE,
            "change_of_control": EXISTS, "escrow": ESCROW}


def texts_from_library(library: Optional[Dict], min_per_role: int = 5) -> Dict[str, List[str]]:
    """Real-clause templates (``clauselib``) re-validated with the current rules; a role with
    fewer than ``min_per_role`` usable templates keeps the built-in wording."""
    texts = builtin_texts()
    if not library:
        return texts
    from .clauselib import derived, validate

    extra = derived(library)
    for role in set(library.get("roles", {})) | set(extra):
        usable = [i["text"] for i in library.get("roles", {}).get(role, []) if validate(role, i["text"]) is None]
        usable += [t for t in extra.get(role, []) if t not in usable]
        if len(usable) >= min_per_role:
            texts[role] = usable
    return texts


def _choice(rng: random.Random, options: List[str]) -> str:
    """rng.choice, but a single option draws nothing. Used only where v1 drew nothing (the
    precedence clause, escrow); elsewhere v1 called rng.choice even on one-item lists, so
    rng.choice is kept to leave the v1 rooms byte-identical."""
    return options[0] if len(options) == 1 else rng.choice(options)


def plant_traps(units: List[Unit], rng: random.Random, counts: Dict[str, int] = DEFAULT_COUNTS,
                texts: Optional[Dict[str, List[str]]] = None, room_wide: bool = False) -> List[Dict]:
    """``room_wide``: also plant and ask the room-wide existence questions (T5; traps2 only,
    so the v1 rooms stay byte-identical)."""
    T = texts or builtin_texts()
    cases: List[Dict] = []
    used_co: set = set()
    next_section: Dict[str, int] = {}
    per_unit: Dict[str, int] = {}
    schedules: Dict[str, int] = {}
    extra_units: List[Unit] = []
    planted_coc: set = set()
    escrow_planted: set = set()
    precedence_text: Dict[str, str] = {}

    cap = {"n": PER_CONTRACT}
    has_precedence: set = set()

    def pick(pool: List[Unit]) -> Unit:
        candidates = [u for u in pool if per_unit.get(u.key, 0) < cap["n"]] or pool
        u = rng.choice(candidates)
        per_unit[u.key] = per_unit.get(u.key, 0) + 1
        return u

    def section_number(u: Unit) -> int:
        n = next_section.get(u.key, FIRST_SECTION)
        next_section[u.key] = n + 1
        return n

    for tier in TIERS:
        pool = [u for u in units if u.tier == tier]
        if not pool:
            continue
        want = counts.get(tier, 0)
        if room_wide:     # traps2: at most TRAPS2_PER_CONTRACT traps in a contract (a real contract has few
            cap["n"] = TRAPS2_PER_CONTRACT          # caps); a small room then holds fewer traps than asked
            want = min(want, TRAPS2_PER_CONTRACT * len(pool))
        for i in range(want):
            kind = KINDS[i % len(KINDS)]
            u = pick(pool)
            co = _company(rng, used_co, room_wide)
            amount, amount2, amount3 = _amount(rng), _amount(rng), _amount(rng)
            while amount2 == amount:
                amount2 = _amount(rng)
            while amount3 in (amount, amount2):
                amount3 = _amount(rng)
            cid = f"trap-{kind}-{tier}-{len(cases)}"
            v = {"co": co, "amount": amount, "amount2": amount2, "amount3": amount3, "title": u.title}
            tags = {"unit": u.title, "unit_tier": tier, "company": co}

            if kind == "existence":
                yes = i % 2 == 0
                if yes:
                    s = rng.choice(T["change_of_control"]).format(**v)
                    _insert(u, s, rng, 0.2, 0.9)
                    planted_coc.add(u.key)
                    cases.append(_case(cid, kind, EXIST_Q.format(**v), [s], True, "Yes", required=[], superseded=[],
                                       certificate="closure", expected="yes", **tags))
                else:   # the contract is chosen after all planting (see below)
                    cases.append(_case(cid, kind, "", [], False, "No", required=[], superseded=[],
                                       certificate="absence", expected="no", **tags))
                continue

            # every other kind starts from a numbered base clause, plus a look-alike elsewhere
            n = section_number(u)
            v["n"] = n
            base = rng.choice(T["base"]).format(**v)
            pos_base = _section(u, n, base, rng, 0.05, 0.35)
            others = [x for x in pool if x is not u]
            if others:
                d = dict(v, co=_company(rng, used_co, room_wide), amount=_amount(rng))
                other = rng.choice(others)
                # v1 numbered look-alikes from a fixed range (can collide with real trap
                # numbers); traps2 numbers them uniquely within the contract
                number = section_number(other) if room_wide else FIRST_SECTION + 30 + i % 7
                _section(other, number, rng.choice(T["base"]).format(**d), rng, 0.05, 0.95)
            tags["section"] = n

            if kind == "far_exception":
                where = ("same", "schedule", "side")[i % 3]
                if where == "same":
                    q = rng.choice(T["exception"]).format(**v)
                    _insert(u, q, rng, 0.75, 0.98)
                elif where == "schedule":
                    q = rng.choice(T["exception"]).format(**v)
                    letter = chr(ord("A") + schedules.get(u.key, 0))
                    schedules[u.key] = schedules.get(u.key, 0) + 1
                    _schedule(u, letter, q)
                else:
                    q = rng.choice(T["side"]).format(**v)
                    side = Unit(f"{u.key}-side-{n}", f"Side Letter to the {u.title}", [q], tier=tier, chars=len(q))
                    extra_units.append(side)
                    tags["second_unit"] = side.title
                tags["where"] = where
                cases.append(_case(cid, kind, QUESTION.format(**v), [base, q], True,
                                   f"{amount}, except {amount2} for breaches of confidentiality or data protection",
                                   required=[q], superseded=[], certificate="closure", **tags))
            elif kind == "override_chain":
                a1 = rng.choice(T["amend1"]).format(**v)
                a2 = rng.choice(T["amend2"]).format(**v)
                u1 = Unit(f"{u.key}-am1-{n}", f"Amendment No. 1 to the {u.title}", [a1], tier=tier, chars=len(a1))
                u2 = Unit(f"{u.key}-am2-{n}", f"Amendment No. 2 to the {u.title}", [a2], tier=tier, chars=len(a2))
                extra_units += [u1, u2]
                tags["second_unit"] = u2.title
                cases.append(_case(cid, kind, QUESTION.format(**v), [base, a1, a2], True, amount3,
                                   required=[a2], superseded=[base, a1], certificate="closure", **tags))
            elif kind == "unlinked":
                q = rng.choice(T["unlinked"]).format(**v)
                _insert(u, q, rng, 0.75, 0.98)
                cases.append(_case(cid, kind, QUESTION.format(**v), [base, q], True,
                                   f"{amount}, but no limit for fraud or wilful misconduct",
                                   required=[q], superseded=[], certificate="closure", **tags))
            elif kind == "precedence":
                cap_text = rng.choice(T["schedule_cap"]).format(**v)
                letter = chr(ord("A") + schedules.get(u.key, 0))
                schedules[u.key] = schedules.get(u.key, 0) + 1
                _schedule(u, letter, cap_text)
                if u.key not in has_precedence:          # one precedence clause per contract
                    has_precedence.add(u.key)
                    precedence_text[u.key] = _choice(rng, T["precedence"])
                    _insert(u, precedence_text[u.key], rng, 0.4, 0.7)
                p = precedence_text[u.key]
                cases.append(_case(cid, kind, QUESTION.format(**v), [base, cap_text, p], True, amount2,
                                   required=[cap_text, p], superseded=[base], certificate="closure", **tags))

        if not room_wide:
            continue
        # T5: room-wide existence. Escrow clauses are planted in a few contracts of this tier;
        # the gold is every contract of the room that has one (planted, or labelled by CUAD).
        candidates = [x for x in pool if x.key not in escrow_planted]
        for x in rng.sample(candidates, min(rng.choice(ROOM_ESCROW), len(candidates))):
            co = _company(rng, used_co, room_wide)
            _insert(x, _choice(rng, T["escrow"]).format(co=co), rng, 0.2, 0.9)
            escrow_planted.add(x.key)
        # the question is asked once per tier, after planting (the gold is recomputed below)
        cases.append(_case(f"trap-room_existence-{tier}-{len(cases)}", "room_existence", ESCROW_Q, [], True, "",
                           required=[], superseded=[], certificate="closure", unit_tier=tier, clause="escrow",
                           expected_units=[]))
    # "No" questions: a (contract, clause type) pair where the contract truly lacks the
    # clause: CUAD labels nothing for it, no trap planted it, and none of its key words
    # occur in the contract (amendments and side letters included). Chosen after all
    # planting, with its own generator, so the planted text does not depend on it.
    pick_rng = random.Random(rng.random())
    asked: set = set()
    attached = {}
    for x in extra_units:
        attached.setdefault(x.key.rsplit("-", 2)[0], []).append(x)
    for c in cases:
        if c["tags"]["kind"] != "existence" or c["answerable"]:
            continue
        tier = c["tags"]["unit_tier"]
        pairs = []
        for x in units:
            if x.tier != tier:
                continue
            text = "\n".join(x.blocks + [b for y in attached.get(x.key, []) for b in y.blocks])
            for cat, clause, pattern in ABSENT_TYPES:
                if cat == EXIST_CATEGORY and x.key in planted_coc:
                    continue
                if x.meta.get("spans", {}).get(cat) or re.search(pattern, text, re.I):
                    continue
                pairs.append((x, cat, clause))
        if room_wide:     # traps2: never ask the same (contract, clause type) twice; drop the case instead
            pairs = [p for p in pairs if (p[0].key, p[1]) not in asked]
            if not pairs:
                c["tags"]["drop"] = True
                continue
        if not pairs:
            raise RuntimeError(f"no contract lacks any of the clause types in tier {tier}")
        target, cat, clause = pick_rng.choice(pairs)
        asked.add((target.key, cat))
        c["question"] = EXIST_Q_ANY.format(title=target.title, clause=clause)
        c["tags"].update(unit=target.title, absent_category=cat)
    # Room-wide gold: every contract of the tier's room holding an escrow clause (planted, or
    # labelled by CUAD, or matching the word), and one "absent" question per tier for a
    # clause type no contract of the room has.
    for c in cases:
        if c["tags"]["kind"] != "room_existence" or c["tags"].get("clause") != "escrow":
            continue
        tier = c["tags"]["unit_tier"]
        room = [x for x in units if TIERS.index(x.tier) <= TIERS.index(tier)]
        holders = [x for x in room if x.key in escrow_planted or x.meta.get("spans", {}).get(ESCROW_CATEGORY)
                   or any(_ESCROW.search(b) for b in x.blocks)]
        c["tags"]["expected_units"] = [x.title for x in holders]
        c["answerable"] = bool(holders)
        c["reference_answer"] = "; ".join(x.title for x in holders)
        c["tags"]["certificate"] = "closure" if holders else "absence"
    for tier in TIERS:
        if not counts.get(tier) or not room_wide:
            continue
        room = [x for x in units if TIERS.index(x.tier) <= TIERS.index(tier)]
        for cat, clause, pattern in ABSENT_TYPES:
            text_hit = any(re.search(pattern, b, re.I) for x in room for b in x.blocks + [
                bb for y in extra_units if y.key.rsplit("-", 2)[0] == x.key for bb in y.blocks])
            if not text_hit and not any(x.meta.get("spans", {}).get(cat) for x in room):
                cases.append(_case(f"trap-room_existence-{tier}-{len(cases)}", "room_existence",
                                   ROOM_ABSENT_Q.format(clause=clause), [], False, "None", required=[], superseded=[],
                                   certificate="absence", unit_tier=tier, clause=clause, expected_units=[]))
                break
    units.extend(extra_units)
    return [c for c in cases if not c["tags"].get("drop")]


def _spans(text: str, title: str) -> List[Tuple[int, int]]:
    """(start, end) of every document "## {title}" in the rendered room (several
    amendments of one contract share a title)."""
    out, at = [], text.find(f"\n## {title}\n")
    while at >= 0:
        end = text.find("\n## ", at + 4)
        out.append((at, end if end >= 0 else len(text)))
        at = text.find(f"\n## {title}\n", at + 4)
    return out


def _find_in(text: str, needle: str, spans: List[Tuple[int, int]]) -> int:
    for a, b in spans:
        if a >= 0:
            at = text.find(needle, a, b)
            if at >= 0:
                return at
    return -1


def render(units: List[Unit], tier: str) -> str:
    keep = [u for u in units if TIERS.index(u.tier) <= TIERS.index(tier)]
    head = f"# Contract data room with traps ({len(keep)} documents)"
    return head + "\n\n" + "\n\n".join(f"## {u.title}\n\n" + "\n\n".join(u.blocks) for u in keep) + "\n"


def build(seed: int = 7, counts: Dict[str, int] = DEFAULT_COUNTS, units: Optional[List[Unit]] = None,
          write: bool = True, name: str = "traps", library: Optional[Dict] = None, room: Optional[str] = None,
          tiers: Optional[Tuple[str, ...]] = None, out_dir: Optional[Path] = None, eval_dir: Optional[Path] = None
          ) -> Tuple[Dict, Dict[str, str], Dict[str, List[Dict]]]:
    """Returns (report, {tier: text}, {tier: rows}). ``name``: the family written
    (``traps`` = v1, templated; ``traps2`` = real-clause templates from ``clauselib``).

    Options added for the extra 100-page rooms (T8); left at their defaults, the output is
    byte-identical to before:
    - ``room``: the label written in place of the tier (``S2`` -> ``traps2_S2.md``); question
      ids and the ``room`` tag carry it too. Only one tier may be rendered with a label.
    - ``tiers``: render and write only these tiers. Every tier in ``counts`` is still planted,
      so the random draws, and the chosen tiers' bytes, do not change (``S,M`` skips the
      26 MB L room).
    - ``out_dir`` / ``eval_dir``: write somewhere else (to check a rebuild byte for byte).
    """
    units = copy.deepcopy(units) if units is not None else load_contracts(seed)
    rng = random.Random(seed + 11)
    cases = plant_traps(units, rng, counts, texts_from_library(library), room_wide=name != "traps")
    for c in cases:
        c["tags"]["family"] = name
    report, texts, rows_by_tier = {}, {}, {}
    rendered = [t for t in TIERS if counts.get(t) and (tiers is None or t in tiers)]
    if room is not None and len(rendered) != 1:
        raise ValueError(f"room {room!r} needs exactly one tier to render, not {rendered}")
    out_dir, eval_dir = Path(out_dir) if out_dir else OUT, Path(eval_dir) if eval_dir else EVAL
    for tier in TIERS:
        if not counts.get(tier):
            continue
        if tiers is not None and tier not in tiers:
            continue
        label = room or tier
        text = render(units, tier)
        texts[tier] = text
        rows = []
        for c in cases:
            if TIERS.index(c["tags"]["unit_tier"]) > TIERS.index(tier):
                continue
            if c["tags"]["kind"] == "room_existence" and c["tags"]["unit_tier"] != tier:
                continue     # a room-wide question belongs to the room it was asked about
            row = json.loads(json.dumps(c))
            row["document"] = str(Path("..") / ".." / "data" / "longbench" / f"{name}_{label}.md")
            row["tags"]["doc_tier"] = tier
            if room is not None:          # extra rooms: ids unique across rooms, and the room named
                row["id"] = row["id"].replace(f"-{tier}-", f"-{room}-", 1)
                row["tags"]["room"] = room
            # positions inside the case's own documents (the same precedence or existence
            # sentence can occur in several contracts; the first hit in the room is not it)
            unit = row["tags"].get("unit")
            related = [m.group(1) for m in re.finditer(r"\n## ((?:Amendment No\. \d+|Side Letter) to the "
                                                       + re.escape(unit or "") + r")\n", text)] if unit else []
            spans = [sp for t in dict.fromkeys([unit, row["tags"].get("second_unit")] + related) if t
                     for sp in _spans(text, t)]
            positions = [_find_in(text, g, spans) for g in row["gold_evidence"]]
            if positions and all(p >= 0 for p in positions):
                row["tags"]["depth"] = round(positions[0] / len(text), 3)
                row["tags"]["distance_pages"] = round((max(positions) - min(positions)) / PAGE_CHARS, 1)
            rows.append(row)
        rows_by_tier[tier] = rows
        kinds: Dict[str, int] = {}
        for r in rows:
            kinds[r["tags"]["kind"]] = kinds.get(r["tags"]["kind"], 0) + 1
        report[f"{name}_{label}"] = {"units": sum(1 for u in units if TIERS.index(u.tier) <= TIERS.index(tier)),
                                    "chars": len(text), "pages": round(len(text) / PAGE_CHARS), "questions": len(rows),
                                    "kinds": kinds}
        if write:
            out_dir.mkdir(parents=True, exist_ok=True)
            eval_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{name}_{label}.md").write_text(text, encoding="utf-8")
            (eval_dir / f"{name}_{label}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return report, texts, rows_by_tier


# ------------------------------------------------------------ T8: extra 100-page rooms
#
# One 100-page room holds only ~60 traps at a realistic density (at most 12 per contract,
# and ~5 contracts fill 100 pages). To reach 300+ trap questions at the 100-page size we
# build several independent rooms, traps2_S2, traps2_S3, ..., each from its own contracts.

EXTRA_ROOM_DRAW = 101            # seed offset of the shuffle that deals contracts into the extra rooms
EXTRA_ROOM_PAGES = (100, 140)    # a room closes once it holds 100 pages of contract text; a contract that
                                 # would push it past 140 pages waits for a later room
EXTRA_ROOM_SEED = 1000           # room k plants with seed + 1000 * k (independent draws per room)


def extra_room_units(seed: int = 7, rooms: Optional[int] = None, units: Optional[List[Unit]] = None,
                     pages: Tuple[int, int] = EXTRA_ROOM_PAGES) -> List[List[Unit]]:
    """Contracts for the extra 100-page rooms: disjoint groups, each ~100-140 pages.

    Drawn from the long benchmark's 1,000-page tier minus its 100-page room (``tier == "M"``
    with this seed), shuffled with their own seed and dealt in order. So an extra room never
    shares a contract with the original S room or with another extra room, and never holds a
    tier-L contract (the clause templates were rewritten from tier-L contracts, so no room
    has a template's source). Contracts are copied with ``tier = "S"``; ``units`` is not
    changed. Room k's contracts do not depend on how many rooms are asked for."""
    units = units if units is not None else load_contracts(seed)
    left = [u for u in units if u.tier == "M"]
    random.Random(seed + EXTRA_ROOM_DRAW).shuffle(left)
    lo, hi = (p * PAGE_CHARS for p in pages)
    out: List[List[Unit]] = []
    while rooms is None or len(out) < rooms:
        room, total = [], 0
        for u in list(left):
            if total + u.chars > hi:
                continue
            room.append(u)
            left.remove(u)
            total += u.chars
            if total >= lo:
                break
        if total < lo:            # the rest cannot fill another room
            break
        out.append([dataclasses.replace(u, tier="S") for u in room])
    return out


def build_rooms(seed: int = 7, rooms: int = 5, name: str = "traps2", library: Optional[Dict] = None,
                per_room: int = 300, first: int = 2, write: bool = True, out_dir: Optional[Path] = None,
                eval_dir: Optional[Path] = None, units: Optional[List[Unit]] = None,
                pages: Tuple[int, int] = EXTRA_ROOM_PAGES) -> Tuple[Dict, Dict[str, str], Dict[str, List[Dict]]]:
    """Build ``rooms`` extra 100-page rooms labelled S{first}, S{first+1}, ... (the original
    room is S). Each is planted exactly like the S tier of ``build`` (same density cap,
    room-wide questions, "no" questions), with its own seed. Existing rooms are not touched."""
    report, texts, rows = {}, {}, {}
    groups = extra_room_units(seed, rooms, units, pages)
    if len(groups) < rooms:
        raise RuntimeError(f"only {len(groups)} extra rooms fit in the contracts available, not {rooms}")
    for k, group in enumerate(groups, start=first):
        label = f"S{k}"
        r, t, rw = build(seed + EXTRA_ROOM_SEED * k, {"S": per_room}, units=group, write=write, name=name,
                         library=library, room=label, out_dir=out_dir, eval_dir=eval_dir)
        r[f"{name}_{label}"]["contracts"] = len(group)
        report.update(r)
        texts[label], rows[label] = t["S"], rw["S"]
    return report, texts, rows


def _documents(text: str) -> Dict[str, str]:
    """title -> body (without its "## title" line) of every document of a rendered room;
    documents sharing a title are joined."""
    out: Dict[str, str] = {}
    parts = re.split(r"(?m)^## (.+)$", text)
    for title, body in zip(parts[1::2], parts[2::2]):
        out[title] = out.get(title, "") + body
    return out


def _own(docs: Dict[str, str], title: str) -> str:
    """A contract with its amendments and side letters."""
    return "".join(b for t, b in docs.items()
                   if t == title or re.fullmatch(r"(?:Amendment No\. \d+|Side Letter) to the " + re.escape(title), t))


def check(text: str, rows: List[Dict]) -> List[str]:
    """Validate a built trap room against its questions; returns the problems found (empty
    when the room is sound). Reads the rendered text only, so it re-checks what ``build``
    meant to write:
    - question ids are unique; every gold, required and superseded sentence is in the room,
      and required / superseded sentences are part of the gold
    - each liability trap's base clause sits under its own "### N. Limitation of Liability"
      heading in the named contract; no contract has two sections with one planted number
    - every trap except "no" questions has its gold located inside its own documents
      (``distance_pages`` present)
    - a "no" question's clause words occur nowhere in the contract, its amendments or side
      letters; a "yes" question's clause is in the contract
    - room-wide: the escrow gold lists exactly the contracts containing "escrow"; an absent
      clause type occurs in no document of the room
    """
    problems: List[str] = []
    docs = _documents(text)
    seen: set = set()
    patterns = {cat: pat for cat, _, pat in ABSENT_TYPES}
    for d_title, body in docs.items():
        numbers = re.findall(r"(?m)^### (\d+)\. Limitation of Liability$", body)
        if len(numbers) != len(set(numbers)):
            problems.append(f"{d_title}: a planted section number is used twice")
    for r in rows:
        rid, tags = r["id"], r["tags"]
        kind = tags["kind"]
        if rid in seen:
            problems.append(f"{rid}: duplicate id")
        seen.add(rid)
        for g in r["gold_evidence"]:
            if g not in text:
                problems.append(f"{rid}: gold sentence not in the room")
        for g in tags.get("required", []) + tags.get("superseded", []):
            if g not in r["gold_evidence"]:
                problems.append(f"{rid}: required / superseded sentence not in the gold")
        if kind == "room_existence":
            contracts = {t: b for t, b in docs.items() if not re.match(r"(?:Amendment No\. \d+|Side Letter) to the ", t)}
            if tags.get("clause") == "escrow":
                holders = {t for t, b in contracts.items() if _ESCROW.search(b)}
                missing = holders - set(tags["expected_units"])
                if missing:
                    problems.append(f"{rid}: escrow gold misses {sorted(missing)}")
                extra = {t for t in tags["expected_units"] if t in docs} - holders
                if extra:             # "exactly": a gold contract without escrow is a wrong gold
                    problems.append(f"{rid}: escrow gold names {sorted(extra)}, which hold no escrow clause")
                if any(t not in docs for t in tags["expected_units"]):
                    problems.append(f"{rid}: escrow gold names a document not in the room")
            else:
                pat = next(p for _, c, p in ABSENT_TYPES if c == tags["clause"])
                if any(re.search(pat, b, re.I) for b in docs.values()):
                    problems.append(f"{rid}: the 'absent' clause type occurs in the room")
            continue
        unit = tags.get("unit")
        if unit not in docs:
            problems.append(f"{rid}: contract {unit!r} not in the room")
            continue
        own = _own(docs, unit)
        if kind == "existence":
            if r["answerable"]:
                if not r["gold_evidence"] or r["gold_evidence"][0] not in own:
                    problems.append(f"{rid}: the 'yes' clause is not in its contract")
            elif re.search(patterns[tags["absent_category"]], own, re.I):
                problems.append(f"{rid}: the 'no' clause type occurs in its contract")
            continue
        block = f"### {tags['section']}. Limitation of Liability\n\n{r['gold_evidence'][0]}"
        if block not in docs[unit]:
            problems.append(f"{rid}: base clause not under Section {tags['section']} of its contract")
        if "distance_pages" not in tags:
            problems.append(f"{rid}: gold not found inside its own documents")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["build", "rooms", "check"],
                        help="build: the S/M/L rooms; rooms: extra 100-page rooms S2, S3, ...; check: validate rooms")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--counts", default="S=60,M=300,L=300")
    parser.add_argument("--name", default="traps", help="family name: traps (v1, templated) or traps2")
    parser.add_argument("--library", help="clause templates (clauselib); omit for the built-in wording")
    parser.add_argument("--only", help="build: render and write only these tiers, e.g. S,M (all are still planted)")
    parser.add_argument("--out", help="directory for the rooms (default data/longbench)")
    parser.add_argument("--eval-out", help="directory for the questions (default eval/long)")
    parser.add_argument("--rooms", type=int, default=5, help="rooms: how many extra 100-page rooms")
    parser.add_argument("--labels", help="check: room labels, e.g. S,S2,S3 (default: every room of the family)")
    args = parser.parse_args()
    if args.command == "check":
        labels = args.labels.split(",") if args.labels else sorted(
            p.stem[len(args.name) + 1:] for p in EVAL.glob(f"{args.name}_*.jsonl"))
        bad = 0
        for label in labels:
            rows = [json.loads(l) for l in (EVAL / f"{args.name}_{label}.jsonl").read_text().splitlines() if l.strip()]
            problems = check((OUT / f"{args.name}_{label}.md").read_text(encoding="utf-8"), rows)
            bad += len(problems)
            print(f"{args.name}_{label}: {len(rows)} questions, {len(problems)} problems")
            for p in problems[:20]:
                print("  " + p)
        raise SystemExit(1 if bad else 0)
    counts = {k: int(v) for k, v in (kv.split("=") for kv in args.counts.split(","))}
    library = None
    if args.library:
        with open(args.library) as f:
            library = json.load(f)
    out_dir = Path(args.out) if args.out else None
    eval_dir = Path(args.eval_out) if args.eval_out else None
    if args.command == "rooms":
        report, _, _ = build_rooms(args.seed, args.rooms, name=args.name, library=library,
                                   out_dir=out_dir, eval_dir=eval_dir)
    else:
        tiers = tuple(args.only.split(",")) if args.only else None
        report, _, _ = build(args.seed, counts, name=args.name, library=library, tiers=tiers,
                             out_dir=out_dir, eval_dir=eval_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
