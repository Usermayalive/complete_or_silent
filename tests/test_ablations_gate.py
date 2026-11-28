"""RQ5 gate-level ablations A4 (fixed k) and A5 (template canaries): no model, no network."""

import random

from gnn_pruner.certify.ablate_gate import (RealQuestion, a4_rows, clopper_pearson_lower, outcome, rank_tables,
                                            real_questions, table_k, template_canaries)
from gnn_pruner.certify.canaries import calibrate, clopper_pearson_upper
from gnn_pruner.document_graph import DocumentGraph
from gnn_pruner.evaluation import EvalCase
from gnn_pruner.tree import build_tree
from gnn_pruner.workers.worker import SentenceIndex

ROOM = """# Master Services Agreement between BETA Logistics and ACME

## 1. Definitions

"Fees" means all amounts invoiced under this Agreement by ACME to BETA Logistics.

## 12. Liability

ACME's total liability shall not exceed the Fees paid in the 12 months before the claim.

## 14. Competition

Neither party shall compete with the other in the territory during the term.

# Supply Agreement between BETA Logistics and GAMMA

## 3. Delivery

GAMMA shall deliver the goods to the warehouse within 30 days of each order.

## 12. Liability

GAMMA's liability is limited to 100,000 USD for all claims.

# Lease Agreement between DELTA Holdings and OMEGA

## 2. Rent

OMEGA shall pay a monthly rent of 4,000 USD to DELTA Holdings.
"""


def room():
    return build_tree(DocumentGraph.from_text(ROOM, title="BETA data room"))


def test_template_canaries_state_invented_facts_and_are_looked_up_two_ways():
    tree = room()
    index = SentenceIndex(tree)
    text = {t for _, t in (s for p in tree.passages() for s in p.sentences)}
    by_question = template_canaries(tree, 20, random.Random(3), index, "question")
    by_common = template_canaries(tree, 20, random.Random(3), index, "common")
    assert [c.text for c in by_question] == [c.text for c in by_common]           # same canaries, other query
    assert all(c.text not in text and c.cls == "template" and c.chapter in c.unit for c in by_question)
    # the question names the invented fact (its name is in the query); the common-word query
    # never holds a number and has at least two words
    assert all(any(w in c.text.lower() for w in c.query) for c in by_question)
    assert all(len(c.query) >= 2 and not any(ch.isdigit() for w in c.query for ch in w) for c in by_common)
    again = template_canaries(tree, 20, random.Random(3), index, "question")
    assert [c.text for c in again] == [c.text for c in by_question]                # deterministic
    try:
        template_canaries(tree, 1, random.Random(0), index, "random")
        raise AssertionError("an unknown query mode must fail")
    except ValueError:
        pass


def test_template_canaries_are_ranked_in_a_hidden_copy_only():
    tree = room()
    index = SentenceIndex(tree)
    before = list(index.texts)
    tables = rank_tables(index, template_canaries(tree, 40, random.Random(0), index, "question"))
    assert index.texts == before                                                     # real index unchanged
    chapters = len(index.chapter_names)
    assert set(tables) == {"room", "unit"} and tables["room"].n == 40
    assert all(1 <= r <= chapters for r in tables["room"].ranks)
    assert all(1 <= k <= chapters for k in tables["room"].k.values())
    # a question that names its invented fact ranks the canary's chapter first, almost always
    assert sorted(tables["room"].ranks)[len(tables["room"].ranks) // 2] == 1


def _case(cid, question, gold, unit=None, family="contracts", kind="cuad"):
    tags = {"family": family, "kind": kind}
    if unit:
        tags["unit"] = unit
    return EvalCase(cid, "room.md", question, "unknown", gold, True, "", tags)


def test_real_questions_find_the_gold_chapter_and_the_deployed_basis():
    tree = room()
    index = SentenceIndex(tree)
    named = _case("a", "Does the Supply Agreement between BETA Logistics and GAMMA limit liability?",
                  ["GAMMA's liability is limited to 100,000 USD for all claims."],
                  unit="Supply Agreement between BETA Logistics and GAMMA")
    unnamed = _case("b", "What monthly rent is paid?", ["OMEGA shall pay a monthly rent of 4,000 USD to DELTA Holdings."])
    no_gold = _case("c", "Is there a non-compete?", [])
    qs = {q.id: q for q in real_questions(tree, index, [named, unnamed, no_gold])}
    assert set(qs) == {"a", "b"}                                                       # no gold: left out
    gold_title = tree.node(qs["a"].gold[0]).title
    assert "GAMMA" in gold_title and qs["a"].basis == "named" and set(qs["a"].gold) <= set(qs["a"].named)
    assert qs["b"].basis == "room" and qs["b"].room_rank == 1                           # "rent" is rare
    assert all(1 <= q.room_rank <= len(index.chapter_names) for q in qs.values())
    trap = _case("t", "What is the liability of ACME?", ["ACME's total liability shall not exceed the Fees paid "
                 "in the 12 months before the claim.", "Neither party shall compete with the other in the "
                 "territory during the term."], family="traps2", kind="far_exception")
    q = real_questions(tree, index, [trap])[0]
    assert len(q.gold) == 1                                                            # traps: base clause only


class _Cal:
    """Stand-in calibration: k by table."""
    def __init__(self, room_k, unit_k):
        self.room_k, self.unit_k = room_k, unit_k

    def k(self, alpha, cls="all", table="room"):
        return self.room_k if table == "room" else self.unit_k


def _q(rank, basis="room", named=(), within=None, gold=("g",)):
    return RealQuestion("x", "cuad", "Does it?", "clause", "single", basis, list(gold), rank, list(named), within)


def test_fixed_k_and_calibrated_k_outcomes():
    qs = [_q(1), _q(3), _q(4), _q(7)]
    rows = a4_rows(qs, _Cal(5, 2), "room", total_chapters=10, alphas=(0.9,))
    fixed, widened, cal = rows
    assert (fixed.misses, fixed.n, fixed.opened, fixed.stated) == (2, 4, 3.0, None)    # ranks 4 and 7 > 3
    assert (widened.misses, widened.opened) == (1, 6.0)                                 # rank 7 > 6
    assert (cal.misses, cal.opened, cal.stated) == (1, 5.0, 0.1)
    assert cal.lower <= cal.rate <= cal.upper
    # deployed: a named unit opened whole misses only when the gold is outside it; a large
    # named unit is ranked within itself and k is capped by its size
    deployed = [_q(50, "named", named=["g", "h"]), _q(50, "named", named=["h"]),
                _q(50, "unit", named=list("abcdefghi"), within=4)]
    m, n, opened = outcome(deployed, lambda q, t: 3 if t == "unit" else 99, "deployed", 100)
    assert (m, n) == (2, 3) and opened == (2 + 1 + 3) / 3
    m, _, opened = outcome(deployed[2:], lambda q, t: 20, "deployed", 100)
    assert m == 0 and opened == 9                                                       # capped at 9 named


def test_one_table_for_every_question_and_clopper_pearson_bounds():
    class T:
        k = {"0.9": 2}
    qs = [_q(1), _q(2), _q(3)]
    assert outcome(qs, table_k({"room": T, "unit": T}, 0.9), "room", 10)[:2] == (1, 3)
    assert clopper_pearson_lower(0, 50) == 0.0
    assert 0 < clopper_pearson_lower(5, 50) < 5 / 50 < clopper_pearson_upper(5, 50)
    assert abs(clopper_pearson_lower(5, 100) - 0.0199) < 0.002


def test_system_calibration_feeds_the_ablation_unchanged():
    tree = room()
    index = SentenceIndex(tree)
    cal = calibrate(tree, index=index, n=20, seed=0)
    qs = [_q(1), _q(len(index.chapter_names))]
    rows = a4_rows(qs, cal, "room", len(index.chapter_names))
    assert [r.label for r in rows][:2] == ["fixed k (round 1)", "fixed k + widening (2k)"]
    assert all(r.opened <= len(index.chapter_names) for r in rows)
