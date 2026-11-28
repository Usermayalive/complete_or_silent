"""RQ5 gate-level ablations A4 (fixed k instead of canaries) and A5 (template instead of
mutation canaries), no model calls. See ``gnn_pruner.certify.ablate_gate`` for the method.

Calibration is built exactly as the certified benchmark system builds it
(``calibrate(tree, n=300, seed=0, type_library=cuad_type_library(...))``), in memory; no
cache file is written. Use S and M rooms only (L needs the machine to itself).

Run: PYTHONPATH=src python scripts/ablations_gate.py contracts S [--json out.json]
"""
import argparse, json, random, sys, time
from pathlib import Path

from gnn_pruner.certify.ablate_gate import (a4_rows, clopper_pearson_lower, designs, outcome, rank_tables,
                                            real_questions, table_k, template_canaries)
from gnn_pruner.certify.canaries import ALPHAS, calibrate, clopper_pearson_upper, cuad_type_library
from gnn_pruner.evaluation import load_cases
from gnn_pruner.tree import tree_from_file
from gnn_pruner.workers.worker import SentenceIndex

ap = argparse.ArgumentParser()
ap.add_argument("family", choices=["contracts", "traps2"])
ap.add_argument("tier", choices=["S", "M"])
ap.add_argument("--n", type=int, default=300, help="canaries per kind")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--json", help="write every number to this file")
args = ap.parse_args()

started = time.perf_counter()
cases = load_cases(f"eval/long/{args.family}_{args.tier}.jsonl")
tree = tree_from_file(cases[0].document)
index = SentenceIndex(tree)
chapters = len(index.chapter_names)
library = cuad_type_library(exclude_titles=[c.title for c in tree.chapters()])
cal = calibrate(tree, index=index, n=args.n, seed=args.seed, type_library=library)
tq = rank_tables(index, template_canaries(tree, args.n, random.Random(args.seed + 1), index, "question"))
tc = rank_tables(index, template_canaries(tree, args.n, random.Random(args.seed + 1), index, "common"))
qs = real_questions(tree, index, cases)
bases = {b: sum(q.basis == b for q in qs) for b in ("named", "unit", "room")}
print(f"# {args.family} {args.tier}: {chapters} chapters, {len(qs)} real questions with gold "
      f"(deployed basis: {bases}); library {len(library)} clauses; {time.perf_counter() - started:.0f}s\n")

named = [q for q in qs if q.basis == "named"]
outside = sum(not set(q.gold) <= set(q.named) for q in named)
print(f"Named units opened whole: {len(named)} questions; gold outside the named unit (routing miss): {outside}\n")

out = {"room": f"{args.family}_{args.tier}", "named_routing_misses": outside, "chapters": chapters, "n_real": len(qs), "bases": bases,
       "kinds": {}, "a4": {}, "a5": {}}
for q in qs:
    out["kinds"][q.kind] = out["kinds"].get(q.kind, 0) + 1


def pct(x):
    return f"{100 * x:.1f}%"


# ---- A4
for view in ("room", "deployed"):
    subset = qs if view == "room" else [q for q in qs if q.basis != "named"]
    if not subset:
        print(f"## A4, view {view}: every question names a unit opened whole; k plays no part\n")
        continue
    rows = a4_rows(subset, cal, view, chapters)
    note = "every question unnamed" if view == "room" else f"questions not opened whole ({len(subset)})"
    print(f"## A4, view {view} ({note})\n")
    print("| Budget | stated miss | chapters opened (mean) | real miss | 95% interval (one-sided bounds) |")
    print("|---|---|---|---|---|")
    for r in rows:
        stated = "none" if r.stated is None else pct(r.stated)
        print(f"| {r.label} | {stated} | {r.opened:.1f} | {r.misses}/{r.n} = {pct(r.rate)} | "
              f"{pct(r.lower)}–{pct(r.upper)} |")
    print()
    from gnn_pruner.workers.orchestrator import SCOPES
    by_kind = {}
    for q in subset:
        rank = q.room_rank if view == "room" or q.basis == "room" else q.within_rank
        k = SCOPES[q.scope]["k"]
        c = by_kind.setdefault(q.kind, [0, 0, 0])
        c[0] += 1
        c[1] += rank > k
        c[2] += rank > 2 * k
    print("Fixed-k misses by kind (round 1 / with widening): " +
          "; ".join(f"{kind} {c[1]}/{c[0]} / {c[2]}/{c[0]}" for kind, c in sorted(by_kind.items())) + "\n")
    out.setdefault("a4_fixed_by_kind", {})[view] = by_kind
    out["a4"][view] = [{"label": r.label, "stated": r.stated, "opened": round(r.opened, 2), "misses": r.misses,
                        "n": r.n, "lower": round(r.lower, 4), "upper": round(r.upper, 4)} for r in rows]

# ---- A5
for view in ("room", "deployed"):
    subset = qs if view == "room" else [q for q in qs if q.basis != "named"]
    table = "room" if view == "room" else "unit"
    if not subset:
        print(f"## A5, view {view}: no question uses a rank budget\n")
        continue
    print(f"## A5, view {view}: one canary table for every question ({len(subset)} questions)\n")
    print("| Canaries | α | k (room / unit) | canary miss (upper) | real miss (upper) | measured ≤ stated | "
          "lower 95% > stated |")
    print("|---|---|---|---|---|---|---|")
    out["a5"][view] = []
    for name, tabs in designs(cal, tq, tc).items():
        for a in ALPHAS:
            m, n, opened = outcome(subset, table_k(tabs, a), view, chapters)
            st = tabs[table]
            up, lo = clopper_pearson_upper(m, n), clopper_pearson_lower(m, n)
            ok = "yes" if m / n <= 1 - a + 1e-9 else "no"
            optimistic = "yes" if lo > 1 - a + 1e-9 else "no"
            print(f"| {name} (n={st.n}) | {a} | {tabs['room'].k[str(a)]} / {tabs['unit'].k[str(a)]} | "
                  f"{pct(st.miss_at_k[str(a)])} ({pct(st.miss_upper[str(a)])}) | "
                  f"{m}/{n} = {pct(m / n)} ({pct(up)}) | {ok} | {optimistic} |")
            out["a5"][view].append({"design": name, "alpha": a, "k_room": tabs["room"].k[str(a)],
                                    "k_unit": tabs["unit"].k[str(a)], "canary_n": st.n,
                                    "canary_miss": st.miss_at_k[str(a)], "canary_upper": st.miss_upper[str(a)],
                                    "real_misses": m, "real_n": n, "real_lower": round(lo, 4), "real_upper": round(up, 4),
                                    "opened": round(opened, 2)})
    print()

ranks = {name: [int(x) for x in sorted(tabs["room"].ranks)] for name, tabs in designs(cal, tq, tc).items()}
ranks["real (room view)"] = sorted(q.room_rank for q in qs)


def pcts(rs):
    if not rs:
        return "-"
    return "/".join(str(rs[min(len(rs) - 1, int(p * len(rs)))]) for p in (0.5, 0.75, 0.9, 0.98))


print("## Rank shape, room table (p50/p75/p90/p98 of the answer chapter's rank)\n")
for name, rs in ranks.items():
    print(f"- {name}: {pcts(rs)} (n={len(rs)})")
out["rank_percentiles"] = {name: pcts(rs) for name, rs in ranks.items()}
out["seconds"] = round(time.perf_counter() - started, 1)
print(f"\n{out['seconds']}s")
if args.json:
    Path(args.json).write_text(json.dumps(out, indent=1))
