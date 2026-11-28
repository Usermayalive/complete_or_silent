"""Baseline B4 on the trap rooms (no model): a Certify-style sufficiency reader against
Complete or Silent's closure and plain workers, with the same oracle judge.

Reviewer question: "why not Certify?" Certify stops once the evidence found is sufficient
to derive an answer; it never asks whether something unread changes it. Here all systems
start from the same place and use a judge that knows the gold, so any difference comes
from the stopping rule alone:

    plain workers           the evidence is the base clause the workers found; nothing
                            else is read; no certificate
    CoS closure             ``certify.closure.expand`` from the base clause with the
                            oracle qualifier worker of ``scripts/ablations_structural.py``
                            (accepts exactly the required provisions), then precedence.
                            Certified when the closure reached its fixpoint with every
                            sweep candidate judged and no precedence conflict (the
                            structural conditions of ``closure_certificate``; there is no
                            answer step to verify here)
    sufficiency (seeded)    ``baselines.sufficiency`` from the same base clause: stops as
                            soon as the requirements are covered
    sufficiency (retrieval) Certify's own reading order: sentences of the room by BM25 on
                            the question, judged one by one until sufficient
    sufficiency (retrieval, rejects superseded)
                            the same, but the oracle also rejects superseded provisions

The sufficiency oracle is a relevance oracle: it accepts every gold sentence (base, required
and superseded alike), as a judge that checks requirements would. That is not the best
case: a superseded clause covers the requirements as well as the amendment that replaced
it. The last row gives the baseline a judge that already knows which clauses are
superseded (knowledge only a defeasibility reader has), as an upper bound.

Per trap kind:
    accuracy-proxy   every gold provision that is not superseded is in the final evidence,
                     and every superseded provision in the evidence is marked superseded
                     (only CoS marks anything)
    reached          every required provision (the carve-out, the amendment, the
                     schedule and its precedence clause) is in the final evidence
    certified        the system issued its certificate (closure / sufficient)
    false cert       certified, but a required provision is missing
    cert & wrong     certified, but the accuracy-proxy fails

Run: PYTHONPATH=src python scripts/baseline_sufficiency.py traps S traps M traps2 S traps2 M
     (pairs of family and tier; S and M only on an 8 GB machine)
"""
import collections
import json
import re
import sys

from gnn_pruner.answer import Completion
from gnn_pruner.baselines.sufficiency import SUFFICIENT, SufficiencyReader
from gnn_pruner.certify import ReverseIndex, build_qualifier_graph
from gnn_pruner.certify.closure import expand
from gnn_pruner.certify.precedence import SUPERSEDED, order
from gnn_pruner.evaluation import load_cases
from gnn_pruner.tree import tree_from_file

KINDS = ["far_exception", "override_chain", "unlinked", "precedence"]
SYSTEMS = ["plain workers", "CoS closure", "sufficiency (seeded)", "sufficiency (retrieval)",
           "sufficiency (retrieval, rejects superseded)"]
MIN_PIECE = 20     # a gold provision split into several sentences: pieces shorter than this are ignored


class Oracle:
    """Qualifier worker that knows the gold (as in scripts/ablations_structural.py):
    required provisions are accepted (restates for caps, qualifies otherwise), everything
    else is irrelevant."""
    def __init__(self, gold):
        self.gold = gold

    def complete(self, system, user, schema):
        v = []
        for m in re.finditer(r"^\[([^\]]+)\] (.*)$", user, re.M):
            t = m.group(2)
            hit = any(t in q or q in t for q in self.gold)
            verdict = ("restates" if "shall not exceed" in t.lower() or "liability" in t.lower() and "fraud" not in t.lower()
                       else "qualifies") if hit else "irrelevant"
            v.append({"sentence_id": m.group(1), "verdict": verdict})
        return Completion(json.dumps({"verdicts": v}), "oracle", 0, 0)


def gold_judge(gold_sids):
    """Sufficiency judge: accepts exactly the sentences of the case's gold provisions (by id:
    the same precedence clause is templated into many contracts)."""
    return lambda text, sid: sid in gold_sids


def _chapter(tree, node_id):
    node = tree.node(node_id)
    while node.parent not in (None, "root"):
        node = tree.node(node.parent)
    return node.id


def run_room(fam, tier):
    cases = [c for c in load_cases(f"eval/long/{fam}_{tier}.jsonl") if c.tags.get("kind") in KINDS]
    tree = tree_from_file(cases[0].document)
    g = build_qualifier_graph(tree)
    rev = ReverseIndex(tree, g)
    reader = SufficiencyReader(tree)
    sent = collections.defaultdict(list)       # text -> sentence ids (templated clauses repeat)
    sids_of_text = []                           # (sid, text) for piece matching
    for p in tree.passages():
        for sid, txt in p.sentences:
            sent[txt].append(sid)
            sids_of_text.append((sid, txt))

    def unit_of(sid):
        return g.unit_of.get(_chapter(tree, tree.sentence(sid)[1]), "")

    def provision(text, unit=None):
        """The sentence id that carries a gold provision: the exact sentence (in the base
        clause's contract when the text occurs in several), else the longest sentence
        that is a piece of it (a side letter's opener is its own sentence)."""
        found = sent.get(text) or [sid for _, sid in sorted(((len(t), sid) for sid, t in sids_of_text
                                                              if len(t) >= MIN_PIECE and t in text), reverse=True)]
        if not found:
            return None
        if unit is not None:
            same = [sid for sid in found if unit_of(sid) == unit]
            if same:
                return same[0]
        return found[0]

    res = collections.defaultdict(collections.Counter)
    rows = []
    unmapped = 0
    for c in cases:
        kind = c.tags["kind"]
        base_sid = provision(c.gold_evidence[0])
        if base_sid is None:
            unmapped += 1
            continue
        base_pid = tree.sentence(base_sid)[1]
        unit = unit_of(base_sid)
        required = [provision(t, unit) for t in c.tags["required"]]
        superseded = [provision(t, unit) for t in c.tags["superseded"]]
        keep = [provision(t, unit) for t in c.gold_evidence if t not in c.tags["superseded"]]
        if None in required + superseded + keep:
            unmapped += 1
            continue
        out = {}
        # plain workers: the base clause only
        out["plain workers"] = ({base_sid}, set(), None)
        # CoS closure with the oracle qualifier worker
        cl = expand(tree, g, rev, [(base_pid, [base_sid])], provider=Oracle(c.tags["required"]))
        ordering = order(tree, cl)
        ev = {base_sid} | {s for i in cl.items for s in i.sentence_ids}
        marked = {s for s in ev if ordering.status_of(tree.sentence(s)[1]) == SUPERSEDED}
        certified = cl.complete and not cl.skipped and not cl.unverified and not ordering.conflicts
        out["CoS closure"] = (ev, marked, certified)
        # sufficiency, from the same base clause and in Certify's own reading order
        judge = gold_judge(set(required + superseded + keep))
        strict = gold_judge(set(required + keep) - set(superseded))
        for name, seeds, j in (("sufficiency (seeded)", [base_sid], judge), ("sufficiency (retrieval)", [], judge),
                               ("sufficiency (retrieval, rejects superseded)", [], strict)):
            r = reader.run(c.question, j, seeds=seeds)
            out[name] = (set(r.evidence), set(), r.certificate == SUFFICIENT)
            res[(name, kind)]["read"] += r.read
        for name, (ev, marked, cert) in out.items():
            reached = all(s in ev for s in required)
            acc = all(s in ev for s in keep) and all(s in marked for s in superseded if s in ev)
            k = res[(name, kind)]
            k["n"] += 1
            k["reached"] += reached
            k["acc"] += acc
            if cert is not None:
                k["cert"] += bool(cert)
                k["false"] += bool(cert) and not reached
                k["cert_wrong"] += bool(cert) and not acc
            rows.append({"id": c.id, "kind": kind, "system": name, "reached": reached, "acc": acc, "certified": cert})
    return res, rows, len(cases), unmapped


def table(fam, tier, res, n_cases, unmapped):
    print(f"\n{fam} {tier}: {n_cases} closure traps ({unmapped} skipped: gold not found as a sentence); oracle judge, no model")
    print("| System | Trap kind | n | accuracy-proxy | required reached | certified | false cert | cert & wrong | mean read |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name in SYSTEMS:
        tot = collections.Counter()
        for kind in KINDS + ["all"]:
            k = tot if kind == "all" else res[(name, kind)]
            if kind != "all":
                tot.update(k)
            n = k["n"]
            certs = "n/a" if name == "plain workers" else f"{k['cert']}/{n}"
            false = "n/a" if name == "plain workers" else f"{k['false']}/{n}"
            wrong = "n/a" if name == "plain workers" else f"{k['cert_wrong']}/{n}"
            read = f"{k['read'] / n:.1f}" if name.startswith("sufficiency") and n else "-"
            label = f"**{kind}**" if kind == "all" else kind
            print(f"| {name} | {label} | {n} | {k['acc']}/{n} | {k['reached']}/{n} | {certs} | {false} | {wrong} | {read} |")


def main(argv):
    pairs = list(zip(argv[0::2], argv[1::2])) or [("traps", "S"), ("traps", "M"), ("traps2", "S"), ("traps2", "M")]
    for fam, tier in pairs:
        if tier == "L":
            raise SystemExit("L rooms must run alone on this machine: use S or M here")
        res, rows, n_cases, unmapped = run_room(fam, tier)
        table(fam, tier, res, n_cases, unmapped)


if __name__ == "__main__":
    main(sys.argv[1:])
