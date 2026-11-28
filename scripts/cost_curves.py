"""RQ4 cost curves, the offline part (no model calls).

What does a guarantee cost? For each room and each alpha (0.90 / 0.95 / 0.98) this
script measures how much of the room Complete or Silent must read before it may certify,
and what the room's own canaries say the miss rate is at that budget.

Three tables, written as whitespace-separated files the paper plots with pgfplots
(``paper_cs/data/cost_*.dat``, header row, ``nan`` where a value does not exist):

``cost_budget.dat``   From the calibration alone. Per room, alpha, table (room = rank among
                      every chapter; unit = rank among the named unit's chapters) and canary
                      class: canaries n, chapters to open k, k as a share of the room's
                      chapters, canary miss rate at k and its Clopper-Pearson 95% upper bound.

``cost_reading.dat``  From the room's real benchmark questions, replaying only the parts of
                      the pipeline that need no model: routing, the reading plan, the
                      lexical ranking. For each question the chapters a certificate needs
                      opened are exactly the ones ``certify.plan.certified_alpha`` checks:
                        named      every chapter of the named unit
                        unit/room  the lexical top k (restricted to the unit for "unit")
                        threshold  every chapter scoring >= tau of the top chapter
                      Per room, alpha, question class and basis: questions, chapters needed
                      (mean), share of the room's tokens in them (mean and max), the canary
                      miss rate the certificate rests on (named and threshold: nan, the
                      first rests on routing, the second on a score quantile whose scores
                      the cache does not keep), and on questions with gold evidence how
                      often the FIRST gold's chapter is outside the needed set ("gold miss":
                      the main clause, the anchor the reading plan must find) with its upper
                      bound. ``gold_all_*`` counts a question when ANY of its gold provisions
                      sits outside the needed set: for trap cases the later provisions
                      (far exceptions, amendments, schedules) are meant to be reached by
                      the closure, not by the reading plan, so this is not a plan failure;
                      it shows how much the certificate leans on the closure.

``cost_curve_<room>.dat``  The same token shares, one row per alpha, one column per
                      question class (wide, for \\addplot).

``cost_runs.dat``     From saved benchmark rows (read-only): per run file, over all its rows,
                      over the questions every run of the room and model answered ("common"), and per
                      certificate kind: questions, and the mean model calls, input and output
                      tokens and seconds (``llm_ms``: wall clock, so it includes waiting on
                      the provider) per question.

Calibration: the room's ``.calibration.v2.json`` cache is used when present (the one the
benchmark used). Otherwise it is recomputed exactly as ``longbench_eval`` does (n=300,
seed=0, CUAD type canaries for contract rooms) and written to ``--cal-dir`` (never next to
the room, so the benchmark keeps building its own). The tree is the benchmark's cached
tree (data/trees, by file hash) when present, else parsed from the room.

Run: PYTHONPATH=src python scripts/cost_curves.py contracts_S contracts_M traps2_S traps2_M \\
         --cal-dir <dir> --out paper_cs/data
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

ALPHAS = (0.90, 0.95, 0.98)
QCLASSES = ("fact", "clause", "existence", "list")
CANARY_CLASSES = ("all", "fact", "clause", "qualifier", "type")
TABLES = ("room", "unit")
RUN_GLOBS = ("eval/runs/long_traps_*.jsonl", "eval/runs/long_traps2_S_*.jsonl")


def fmt(x) -> str:
    """A cell: nan for missing, 4 decimals for floats."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "nan"
    if isinstance(x, float):
        return f"{x:.4f}"
    return str(x)


def write_dat(path: Path, header: Sequence[str], rows: Iterable[Sequence]) -> int:
    rows = list(rows)
    path.write_text(" ".join(header) + "\n" + "".join(" ".join(fmt(c) for c in r) + "\n" for r in rows))
    return len(rows)


def mean(xs: Sequence[float]) -> float:
    return statistics.fmean(xs) if xs else float("nan")


# --------------------------------------------------------------------- rooms

def load_tree(doc: str):
    """The benchmark's cached tree for this file when there is one, else a fresh parse
    (same parser; the cache only adds summaries, which nothing here reads)."""
    from gnn_pruner.tree import DocTree, TREE_VERSION, tree_from_file
    from gnn_pruner.upload import cache_path

    cached = cache_path(doc)
    if cached.exists():
        tree = DocTree.load(str(cached))
        if tree.version == TREE_VERSION:
            return tree, "cache"
    return tree_from_file(doc), "parsed"


def load_calibration(room: str, tree, index, cal_dir: Optional[Path]):
    """Benchmark cache, else ``cal_dir`` copy, else recompute (same n, seed, library)."""
    from gnn_pruner.certify.canaries import Calibration, calibrate, cuad_type_library

    bench = Path(f"data/longbench/{room}.calibration.v2.json")
    if bench.exists():
        return Calibration.load(str(bench)), "benchmark cache"
    mine = cal_dir / f"{room}.calibration.v2.json" if cal_dir else None
    if mine is not None and mine.exists():
        return Calibration.load(str(mine)), "recomputed (cached in --cal-dir)"
    family = room.rsplit("_", 1)[0]
    library = None
    if family == "contracts" or family.startswith("traps"):
        library = cuad_type_library(exclude_titles=[c.title for c in tree.chapters()])
    t0 = time.perf_counter()
    cal = calibrate(tree, index=index, n=300, seed=0, type_library=library)
    if mine is not None:
        mine.parent.mkdir(parents=True, exist_ok=True)
        cal.save(str(mine))
    return cal, f"recomputed ({time.perf_counter() - t0:.0f} s)"


def chapter_tokens(tree, chapters: Sequence[str]) -> Dict[str, int]:
    from gnn_pruner.prompt import count_tokens

    return {c: sum(count_tokens(p.text) for p in tree.passages(c)) for c in chapters}


# -------------------------------------------------------------- budget table

def budget_rows(room: str, cal) -> List[List]:
    rows = []
    for table in TABLES:
        for cls in CANARY_CLASSES:
            st = cal.tables[table].get(cls)
            if st is None:
                continue
            for a in ALPHAS:
                k = st.k.get(str(a))
                rows.append([room, a, table, cls, st.n, k, cal.chapters, k / cal.chapters if k else float("nan"),
                             st.miss_at_k.get(str(a)), st.miss_upper.get(str(a))])
    return rows


# ------------------------------------------------------------- reading table

def needed_chapters(tree, index, gate, cal, question: str, alpha: float):
    """The chapters a certificate at ``alpha`` needs opened, and the plan (no model):
    mirrors workers.orchestrator.ask and certify.plan.certified_alpha."""
    from gnn_pruner.certify.plan import above_threshold, reading_plan
    from gnn_pruner.workers.orchestrator import NAMED_AS_FILTER
    from gnn_pruner.workers.routing import route, words

    r = route(tree, question)
    terms = r.content or words(question)
    plan = reading_plan(cal, question, r.chapters, alpha)
    within = r.chapters if len(r.chapters) > NAMED_AS_FILTER else None
    allowed = [c for c in gate.chapters if within is None or c in within]
    if plan.basis == "named":
        return list(plan.chapters), plan, r
    if plan.basis == "threshold":
        return above_threshold(index.best_per_chapter(terms), plan.threshold, gate.chapters), plan, r
    ranking = [c for c in gate.lexical(terms) if c in allowed]
    ranking += [c for c in allowed if c not in set(ranking)]
    return ranking[:plan.k], plan, r


def gold_chapter(index, tree, text: str, unit: Optional[str]) -> Optional[str]:
    """Chapter of the gold sentence, searched inside the case's unit when it names one
    (identical boilerplate sits in many contracts)."""
    exclude = set()
    if unit:
        inside = {c.id for c in tree.chapters() if unit in c.title}
        if inside:
            exclude = set(index.chapter_names) - inside
    return index.best_chapter(text, exclude=exclude)


def reading_rows(room: str, tree, index, cal) -> List[Dict]:
    """One record per (question, alpha)."""
    from gnn_pruner.certify.plan import CANARY_CLASS
    from gnn_pruner.evaluation import load_cases
    from gnn_pruner.workers.gate import Gate

    gate = Gate(tree, index)
    toks = chapter_tokens(tree, gate.chapters)
    total = sum(toks.values())
    out = []
    for case in load_cases(f"eval/long/{room}.jsonl"):
        golds = list(case.gold_evidence or [])
        unit = case.tags.get("unit")
        gch = {gold_chapter(index, tree, g, unit) for g in golds[:1]} - {None}         # the main clause
        gall = {gold_chapter(index, tree, g, unit) for g in golds} - {None}           # every provision
        for a in ALPHAS:
            need, plan, _ = needed_chapters(tree, index, gate, cal, case.question, a)
            rec = {"room": room, "id": case.id, "kind": case.tags.get("kind"), "alpha": a,
                   "qclass": plan.question_class, "basis": plan.basis, "chapters": len(need),
                   "token_share": sum(toks.get(c, 0) for c in need) / total if total else float("nan"),
                   "canary_miss": float("nan"), "canary_upper": float("nan")}
            if plan.basis in ("unit", "room"):
                st = cal.stats(CANARY_CLASS[plan.question_class], plan.basis)
                rec["canary_miss"] = st.miss_at_k[str(a)]
                rec["canary_upper"] = st.miss_upper[str(a)]
            if gch:
                rec["gold_miss"] = not (gch & set(need))
                rec["gold_all_miss"] = not gall <= set(need)
            out.append(rec)
    return out


def summarize_reading(records: Sequence[Dict]) -> List[List]:
    from gnn_pruner.certify.canaries import clopper_pearson_upper

    groups = defaultdict(list)
    for r in records:
        groups[(r["room"], r["alpha"], r["qclass"], r["basis"])].append(r)
        groups[(r["room"], r["alpha"], "all", "all")].append(r)
    rows = []
    for (room, a, qc, basis), rs in sorted(groups.items()):
        g = [r["gold_miss"] for r in rs if "gold_miss" in r]
        ga = [r["gold_all_miss"] for r in rs if "gold_all_miss" in r]
        miss = [r["canary_miss"] for r in rs if not math.isnan(r["canary_miss"])]
        upper = [r["canary_upper"] for r in rs if not math.isnan(r["canary_upper"])]
        rows.append([room, a, qc, basis, len(rs), mean([r["chapters"] for r in rs]),
                     mean([r["token_share"] for r in rs]), max(r["token_share"] for r in rs),
                     max(miss) if miss else float("nan"), max(upper) if upper else float("nan"),
                     len(g), sum(g), sum(g) / len(g) if g else float("nan"),
                     clopper_pearson_upper(sum(g), len(g)) if g else float("nan"),
                     sum(ga), sum(ga) / len(ga) if ga else float("nan")])
    return rows


def curve_rows(records: Sequence[Dict], room: str) -> List[List]:
    rows = []
    for a in ALPHAS:
        rs = [r for r in records if r["room"] == room and r["alpha"] == a]
        row = [a]
        for qc in QCLASSES + ("all",):
            sel = [r for r in rs if qc == "all" or r["qclass"] == qc]
            row += [mean([r["token_share"] for r in sel]), mean([r["chapters"] for r in sel]), len(sel)]
        rows.append(row)
    return rows


# ---------------------------------------------------------------- run costs

def _read_rows(path: str) -> List[Dict]:
    recs = []
    for line in Path(path).read_text().splitlines():
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:   # a run still writing its last line
            continue
    return [r for r in recs if "calls" in r]   # a row that failed before any call was counted


def run_rows(paths: Sequence[str]) -> List[List]:
    """Per run file: mean calls / tokens / seconds per question over all its rows ("all"),
    over the questions every run file of the same room and model answered ("common", so
    systems are compared on the same questions), and per certificate kind."""
    parsed = []
    for path in paths:
        m = re.match(r"long_([a-z0-9]+)_([SML])_(.+?)_([a-z]+-.+)$", Path(path).stem)
        fam, tier, system, model = m.groups() if m else ("?", "?", Path(path).stem, "?")
        parsed.append((f"{fam}_{tier}", system, model.replace("gemini-gemini-", "gemini-"), _read_rows(path)))
    common: Dict[tuple, set] = {}
    for room, _, model, recs in parsed:
        ids = {r["id"] for r in recs}
        key = (room, model)
        common[key] = common[key] & ids if key in common else ids
    rows = []
    for room, system, model, recs in parsed:
        groups = {"all": recs, "common": [r for r in recs if r["id"] in common[(room, model)]]}
        for r in recs:
            if r.get("certificate"):
                groups.setdefault(r["certificate"], []).append(r)
        for kind, rs in groups.items():
            rows.append([room, system, model, kind, len(rs),
                         mean([r["calls"] for r in rs]), mean([r["input_tokens"] for r in rs]),
                         mean([r["output_tokens"] for r in rs]), mean([r["llm_ms"] / 1000 for r in rs])])
    return rows


# ---------------------------------------------------------------------- main

def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rooms", nargs="*", default=["contracts_S", "contracts_M", "traps2_S", "traps2_M"])
    ap.add_argument("--out", default="paper_cs/data")
    ap.add_argument("--cal-dir", default=None, help="where recomputed calibrations are kept")
    ap.add_argument("--runs-only", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cal_dir = Path(args.cal_dir) if args.cal_dir else None

    runs = sorted({p for g in RUN_GLOBS for p in glob.glob(g)})
    n = write_dat(out / "cost_runs.dat", ["room", "system", "model", "certificate", "n", "calls", "input_tokens",
                                          "output_tokens", "seconds"], run_rows(runs))
    print(f"cost_runs.dat: {n} rows from {len(runs)} run files")
    if args.runs_only:
        return

    from gnn_pruner.workers.worker import SentenceIndex

    budget, records = [], []
    for room in args.rooms:
        if room.endswith("_L"):
            raise SystemExit("L rooms must run alone (8 GB machine); not from this script")
        doc = f"data/longbench/{room}.md"
        tree, src = load_tree(doc)
        index = SentenceIndex(tree)
        cal, how = load_calibration(room, tree, index, cal_dir)
        print(f"{room}: tree {src}, {cal.chapters} chapters, calibration {how}")
        budget += budget_rows(room, cal)
        recs = reading_rows(room, tree, index, cal)
        records += recs
        q = len(recs) // len(ALPHAS)
        write_dat(out / f"cost_curve_{room}.dat",
                  ["alpha"] + [f"{s}_{qc}" for qc in QCLASSES + ("all",) for s in ("tok", "ch", "n")],
                  curve_rows(recs, room))
        print(f"  {q} questions replayed")
        del tree, index
    write_dat(out / "cost_budget.dat", ["room", "alpha", "table", "class", "n", "k", "chapters", "chapter_share",
                                        "canary_miss", "canary_upper"], budget)
    write_dat(out / "cost_reading.dat", ["room", "alpha", "qclass", "basis", "questions", "chapters_mean",
                                         "token_share_mean", "token_share_max", "canary_miss", "canary_upper",
                                         "gold_n", "gold_miss", "gold_miss_rate", "gold_miss_upper",
                                         "gold_all_miss", "gold_all_miss_rate"],
              summarize_reading(records))
    (out / "cost_reading_questions.json").write_text(json.dumps(records, indent=0))
    print("written:", ", ".join(sorted(p.name for p in out.glob("cost_*"))))


if __name__ == "__main__":
    main()
