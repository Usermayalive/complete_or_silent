"""RQ4 cost curves (scripts/cost_curves.py) and the Q7.1 answer-order check
(scripts/check_answer_order.py). No network, no model, no benchmark files."""

import importlib.util
import json
import math
from pathlib import Path

from gnn_pruner.certify.canaries import Calibration, ClassCalibration
from gnn_pruner.document_graph import DocumentGraph
from gnn_pruner.tree import build_tree

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cost = _load("cost_curves")
order = _load("check_answer_order")

ROOM = """# Supply Agreement between BETA and GAMMA

## 1. Term

This Agreement runs for three years from the Effective Date.

## 2. Escrow

The Supplier shall deposit the source code with an escrow agent.

# Lease Agreement between DELTA and OMEGA

## 1. Rent

The Tenant shall pay monthly rent to the Landlord.

## 2. Insurance

The Tenant shall keep the premises insured against fire.

# Services Agreement between KAPPA and SIGMA

## 1. Fees

The Customer shall pay the fees within thirty days of invoice.
"""


def _stats(k, miss=0.05, upper=0.09):
    return ClassCalibration(100, {"0.9": k}, {"0.9": miss}, {"0.9": upper})


# ------------------------------------------------------------------ cost curves

def test_dat_cells_and_header(tmp_path):
    path = tmp_path / "x.dat"
    assert cost.write_dat(path, ["a", "b", "c"], [[0.9, None, float("nan")], ["room", 3, 0.123456]]) == 2
    lines = path.read_text().splitlines()
    assert lines == ["a b c", "0.9000 nan nan", "room 3 0.1235"]


def test_budget_rows_share_of_room():
    cal = Calibration(20, {"room": {"all": _stats(5)}, "unit": {"all": _stats(2)}}, 0)
    rows = {(r[1], r[2], r[3]): r for r in cost.budget_rows("r", cal) if r[1] == 0.9}
    assert rows[(0.9, "room", "all")][5:] == [5, 20, 0.25, 0.05, 0.09]
    assert rows[(0.9, "unit", "all")][5] == 2


def test_needed_chapters_named_unit_and_room_top_k():
    from gnn_pruner.workers.gate import Gate
    from gnn_pruner.workers.worker import SentenceIndex

    tree = build_tree(DocumentGraph.from_text(ROOM, title="room"))
    index = SentenceIndex(tree)
    gate = Gate(tree, index)
    cal = Calibration(3, {"room": {"all": _stats(1), "clause": _stats(1), "type": _stats(1)},
                          "unit": {"all": _stats(1)}}, 0)
    lease = next(c.id for c in tree.chapters() if c.title.startswith("Lease"))
    supply = next(c.id for c in tree.chapters() if c.title.startswith("Supply"))
    need, plan, _ = cost.needed_chapters(tree, index, gate, cal,
                                         "Does the Lease Agreement between DELTA and OMEGA require insurance?", 0.9)
    assert (plan.basis, need) == ("named", [lease])           # a small named unit is read whole
    need, plan, _ = cost.needed_chapters(tree, index, gate, cal, "Who holds the source code escrow?", 0.9)
    assert (plan.basis, need) == ("room", [supply])            # no unit named: the lexical top k
    toks = cost.chapter_tokens(tree, gate.chapters)
    assert all(v > 0 for v in toks.values())


def test_reading_summary_and_curve():
    recs = [{"room": "r", "alpha": 0.9, "qclass": "fact", "basis": "room", "chapters": 2, "token_share": 0.2,
             "canary_miss": 0.05, "canary_upper": 0.08, "gold_miss": False, "gold_all_miss": True},
            {"room": "r", "alpha": 0.9, "qclass": "fact", "basis": "room", "chapters": 4, "token_share": 0.4,
             "canary_miss": 0.05, "canary_upper": 0.08, "gold_miss": True, "gold_all_miss": True},
            {"room": "r", "alpha": 0.9, "qclass": "clause", "basis": "named", "chapters": 1, "token_share": 0.1,
             "canary_miss": float("nan"), "canary_upper": float("nan")}]
    rows = {(r[2], r[3]): r for r in cost.summarize_reading(recs)}
    fact = rows[("fact", "room")]
    assert fact[4:8] == [2, 3.0, fact[6], 0.4] and math.isclose(fact[6], 0.3)
    assert fact[10:13] == [2, 1, 0.5]
    assert fact[14:16] == [2, 1.0]                            # a later provision outside counts even when the main clause is in
    assert math.isnan(rows[("clause", "named")][8])           # named: no canary miss, it rests on routing
    assert rows[("all", "all")][4] == 3
    curve = cost.curve_rows(recs, "r")
    assert len(curve) == len(cost.ALPHAS) and math.isclose(curve[0][1], 0.3)


def test_run_rows_common_questions_and_partial_line(tmp_path):
    a = tmp_path / "long_traps2_S_workers_gemini-gemini-x.jsonl"
    b = tmp_path / "long_traps2_S_workers_certify_gemini-gemini-x.jsonl"
    row = lambda i, calls, cert=None: dict(id=i, calls=calls, input_tokens=100 * calls, output_tokens=10,
                                           llm_ms=2000, **({"certificate": cert} if cert else {}))
    a.write_text(json.dumps(row("q1", 2)) + "\n")
    b.write_text(json.dumps(row("q1", 4, "closure")) + "\n" + json.dumps(row("q2", 8, "absence")) + "\n{\"id\": \"q3\", ")
    rows = {(r[1], r[3]): r for r in cost.run_rows([str(a), str(b)])}
    assert rows[("workers_certify", "all")][4:6] == [2, 6.0]
    assert rows[("workers_certify", "common")][4:6] == [1, 4.0]   # only q1 was answered by both
    assert rows[("workers_certify", "absence")][4] == 1
    assert rows[("workers", "all")][8] == 2.0


# ------------------------------------------------------------------ answer order

SENTS = [("p1", "Liability shall not exceed 100 USD."), ("p1", "This applies to all claims."),
         ("p2", "Notwithstanding Section 4, liability for data breaches shall not exceed 500 USD."),
         ("p3", "Section 4 is hereby deleted and replaced: liability shall not exceed 300 USD."),
         ("p9", "\"Agreement\" means this agreement.")]
PACK = " ".join(s for _, s in SENTS)


def test_segment_pack_groups_sentences_by_passage():
    items = order.segment_pack(PACK, SENTS)
    assert [i["passages"] for i in items] == [["p1"], ["p2"], ["p3"], ["p9"]]
    assert items[0]["text"] == "Liability shall not exceed 100 USD. This applies to all claims."


def test_cited_labels_first_appearance_and_nested_brackets():
    ans = "Cap 100 USD [E1: 4. Liability - answer], except data [E3, E2]; see [E2: 1. Title [TBD] / (6/7)] and E7."
    assert order.cited_labels(ans) == [1, 3, 2]


def test_key_sentence_skips_a_lead_in():
    p = "This side letter supplements the Agreement. Notwithstanding Section 4, liability for breaches is 50 USD."
    assert order.key_sentence(p).startswith("Notwithstanding")


def _case(kind, gold):
    return {"tags": {"kind": kind}, "gold_evidence": gold}


def test_check_order_and_citations():
    items = order.segment_pack(PACK, SENTS)
    roles = order.case_roles(_case("far_exception", [SENTS[0][1], SENTS[2][1]]))
    ok = order.check("Cap is 100 USD [E1], but 500 USD for data breaches [E2].", items, roles)
    assert ok["eligible"] and ok["in_order"] and ok["all_cited"]
    late = order.check("500 USD for data breaches [E2]; otherwise 100 USD [E1].", items, roles)
    assert late["all_cited"] and not late["in_order"]
    missing = order.check("Cap is 100 USD [E1].", items, roles)
    assert missing["in_order"] and not missing["all_cited"]
    chain = order.case_roles(_case("override_chain", [SENTS[0][1], SENTS[3][1]]))
    assert order.check("Was 100 USD [E1], now 300 USD [E3].", items, chain)["in_order"]


def test_check_needs_main_and_a_qualification_in_the_pack():
    items = order.segment_pack(SENTS[0][1], SENTS[:1])
    roles = order.case_roles(_case("unlinked", [SENTS[0][1], SENTS[2][1]]))
    res = order.check("Cap is 100 USD [E1].", items, roles)
    assert not res["eligible"]
    assert order.case_roles(_case("existence", [SENTS[0][1]])) == []
