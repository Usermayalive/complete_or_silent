"""Baseline B2 readings: strong RAG (BM25 + dense + cross-encoder) at the CoS budget.

Retrieval only: no answer model, no API calls. For every question the script builds the
pack each stage would send (BM25 alone, dense alone, the two fused, fused + reranked)
at one or more token budgets and scores it the way ``longbench_eval`` does:

- **hit**: the gold text is in the pack (word-3-gram coverage >= 0.5; a two-hop question
  needs both parts)
- traps only:
  - **base hit**: the base clause (first gold sentence) is in the pack
  - **override in pack**: every required provision (the exception, the final amendment,
    the unlinked carve-out, the precedence clause) is in the pack, exactly
  - **qualifier recall**: share of the required provisions in the pack
  - **complete**: base hit and override in pack: the pack holds both halves of the answer

``--matched RUNFILE`` adds a row where each question gets exactly the tokens the CoS pack
used for it (``pack_tokens`` in a ``workers_certify`` run file), next to that run's own
readings on the same questions.

Run (S and M only; L must run alone):
    run.sh --with sentence-transformers python scripts/baseline_rerank.py traps2 S \
        --matched eval/runs/long_traps2_S_workers_certify_gemini-gemini-3.5-flash-lite.jsonl
    run.sh --with sentence-transformers python scripts/baseline_rerank.py contracts M
"""
import argparse
import json
import re
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

from gnn_pruner.baselines.rerank import COS_PACK_TOKENS, MODES, RerankBaseline, fill
from gnn_pruner.embeddings import load_embedder
from gnn_pruner.evaluation import load_cases
from gnn_pruner.longbench_eval import HIT, _norm, _score_traps, coverage
from gnn_pruner.prompt import count_tokens

TRAP_KINDS = ("far_exception", "override_chain", "unlinked", "precedence")


def score(case, text: str) -> dict:
    """The readings of one pack (see the module docstring)."""
    kind = case.tags.get("kind")
    row = {"id": case.id, "kind": kind, "pack_tokens": count_tokens(text)}
    if case.gold_evidence:
        covs = [coverage(g, text) for g in case.gold_evidence]
        row["coverage"] = round(min(covs) if kind == "needle_2hop" else max(covs), 3)
        row["hit"] = row["coverage"] >= HIT
    if kind in TRAP_KINDS:
        row["base_hit"] = coverage(case.gold_evidence[0], text) >= HIT
        _score_traps(row, case, text)
        row.pop("pack_text", None)
        row["override_in"] = row.get("qualifier_recall") == 1.0
        row["complete"] = row["base_hit"] and row["override_in"]
    return row


def tokens_needed(case, order, chunks):
    """Tokens a pack filled in ``order`` needs before every required provision is in it
    (None: some provision is not among the ranked candidates). A provision is located by
    its longest sentence, whitespace and case normalised."""
    need = 0
    for q in case.tags.get("required") or []:
        key = _norm(max(re.split(r"(?<=[.;])\s+(?=[A-Z])", q), key=len))
        used, found = 0, None
        for i in order:
            used += chunks[i].tokens
            if key in _norm(chunks[i].text):
                found = used
                break
        if found is None:
            return None
        need = max(need, found)
    return need


def mean(vals):
    vals = [float(v) for v in vals if v is not None]
    return f"{sum(vals) / len(vals):.2f}" if vals else "-"


def table(title: str, groups: dict, kinds: list, trap: bool) -> None:
    """One markdown table: rows = variant, columns = readings per kind."""
    print(f"\n{title}")
    if trap:
        head = ["Variant", "tokens"] + [f"{k}: base / override / complete" for k in kinds if k in TRAP_KINDS]
        head += ["existence hit"] if "existence" in kinds else []
    else:
        head = ["Variant", "tokens"] + [f"{k} hit" for k in kinds] + ["all hit"]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for name, rows in groups.items():
        cells = [name, f"{sum(r['pack_tokens'] for r in rows) / max(len(rows), 1):.0f}"]
        if trap:
            for k in kinds:
                if k not in TRAP_KINDS:
                    continue
                rs = [r for r in rows if r["kind"] == k]
                cells.append(f"{mean(r['base_hit'] for r in rs)} / {mean(r['override_in'] for r in rs)} / "
                             f"{mean(r['complete'] for r in rs)} (n={len(rs)})")
            if "existence" in kinds:
                rs = [r for r in rows if r["kind"] == "existence" and "hit" in r]
                cells.append(f"{mean(r['hit'] for r in rs)} (n={len(rs)})")
        else:
            for k in kinds:
                rs = [r for r in rows if r["kind"] == k]
                cells.append(f"{mean(r['hit'] for r in rs)} (n={len(rs)})")
            cells.append(f"{mean(r['hit'] for r in rows if 'hit' in r)} (n={sum('hit' in r for r in rows)})")
        print("| " + " | ".join(cells) + " |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("family", choices=["contracts", "traps2"])
    ap.add_argument("tier", choices=["S", "M"])
    ap.add_argument("--budgets", default=f"{COS_PACK_TOKENS},{2 * COS_PACK_TOKENS}")
    ap.add_argument("--matched", help="a workers_certify run file: per-question CoS pack budgets")
    ap.add_argument("--out", help="write per-question rows (jsonl) here")
    args = ap.parse_args()
    budgets = [int(b) for b in args.budgets.split(",")]

    cases = load_cases(f"eval/long/{args.family}_{args.tier}.jsonl")
    trap = args.family.startswith("traps")
    # questions with something to find; room-wide questions are not a retrieval question
    cases = [c for c in cases if c.gold_evidence and c.tags.get("kind") != "room_existence"]
    t0 = time.perf_counter()
    rag = RerankBaseline(cases[0].document, load_embedder("st:all-MiniLM-L6-v2"))
    build = time.perf_counter() - t0
    print(f"{args.family} {args.tier}: {len(rag.chunks)} chunks, {len(cases)} questions with gold, "
          f"build {build:.1f}s", file=sys.stderr)

    groups = defaultdict(list)
    rerank_ms = []
    order = {}
    for c in cases:
        for mode in MODES:
            s = time.perf_counter()
            order[(c.id, mode)] = rag.rank(c.question, mode)
            if mode == "rerank":
                rerank_ms.append((time.perf_counter() - s) * 1000)
        for b in budgets:
            for mode in MODES:
                ids = fill(order[(c.id, mode)], rag.chunks, b)
                groups[f"{mode} @{b}"].append(score(c, " ".join(rag.chunks[i].text for i in ids)))

    matched = {}
    if args.matched:
        cos = {}
        for line in Path(args.matched).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                cos[r["id"]] = r
        for c in cases:
            r = cos.get(c.id)
            if r is None or r.get("pack_tokens") is None:
                continue
            ids = fill(order[(c.id, "rerank")], rag.chunks, int(r["pack_tokens"]))
            row = score(c, " ".join(rag.chunks[i].text for i in ids))
            matched.setdefault("rerank @CoS tokens, same question", []).append(row)
            mine = {"id": c.id, "kind": r["kind"], "pack_tokens": r["pack_tokens"]}
            if "hit" in r:
                mine["hit"] = r["hit"]
            if c.tags.get("kind") in TRAP_KINDS:
                text = r.get("pack_text") or ""
                mine.update(score(c, text) if text else {})
                mine["pack_tokens"] = r["pack_tokens"]
            matched.setdefault("CoS (its run file)", []).append(mine)

    kinds = list(dict.fromkeys(c.tags.get("kind") for c in cases))
    table(f"{args.family} {args.tier}: retrieval only, fixed budgets", dict(groups), kinds, trap)
    if matched:
        table(f"{args.family} {args.tier}: per-question CoS budget ({len(matched['CoS (its run file)'])} questions "
              f"of {Path(args.matched).name})", matched, kinds, trap)
    if trap:   # how far down each ranking the override sits
        print(f"\n{args.family} {args.tier}: tokens a pack needs before every required provision is in it "
              "(median; 'missed' = not among the ranked candidates: top 100 per list, 50 reranked)")
        tk = [k for k in kinds if k in TRAP_KINDS]
        print("| Ranking | " + " | ".join(tk) + " |")
        print("|" + "---|" * (len(tk) + 1))
        for mode in MODES:
            cells = []
            for k in tk:
                vals = [tokens_needed(c, order[(c.id, mode)], rag.chunks) for c in cases if c.tags.get("kind") == k]
                got = sorted(v for v in vals if v is not None)
                med = got[len(got) // 2] if got else None
                cells.append(f"{med if med is not None else '-'} (missed {len(vals) - len(got)}/{len(vals)})")
            print(f"| {mode} | " + " | ".join(cells) + " |")
    rerank_ms.sort()
    print(f"\nchunks {len(rag.chunks)}; build {build:.1f}s; rerank ranking median "
          f"{rerank_ms[len(rerank_ms) // 2]:.0f} ms/question; peak RSS "
          f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.0f} MB")
    if args.out:
        with open(args.out, "w") as fh:
            for name, rows in list(groups.items()) + list(matched.items()):
                for r in rows:
                    fh.write(json.dumps({"variant": name, **r}) + "\n")


if __name__ == "__main__":
    main()
