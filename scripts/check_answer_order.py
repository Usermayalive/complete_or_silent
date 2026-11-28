"""Q7.1: is a certified answer written in the right order? (No model calls.)

The answer prompt asks: state the main clause first, then what qualifies it, then what
overrides it, citing each. This script checks that on answers already saved by the
benchmark (eval/runs/*certify*.jsonl, read-only), deterministically:

1. **Pack items.** A saved row keeps the evidence the answer saw as ``pack_text``: the
   items' quotes joined by spaces, in label order (E1, E2, ...). The room's tree is
   loaded and the text is cut back into its sentences; consecutive sentences of one
   passage form one item (the board keeps one finding per passage), so the n-th piece
   is item En.
2. **Roles.** Each trap case stores its provisions. The first gold provision is the main
   clause. The others are qualifications (an exception or carve-out: far_exception,
   unlinked) or overrides (an amendment, a schedule that prevails, the precedence clause
   itself: override_chain, precedence). An item holding one of them (its longest
   sentence, so a lead-in quoted apart does not hide it) takes its role;
   other items (definitions, neighbours) have no role and are ignored.
3. **Citations.** Labels are read from the answer in order of first appearance
   ("[E2]", "[E2: Schedule A - restates]", "[E1, E3]").
4. **Checks.** ``in_order``: the main clause is cited, and the roles of the cited role
   items never go backwards (main, then qualifications, then overrides; several items
   of one role may come in any order). ``all_cited``: every role item in the pack is
   cited. A row counts only when it answered and its pack holds the main clause and at
   least one qualification or override (otherwise there is nothing to order).

Limits, stated so the numbers are read right: (a) the pack drops an item that would
exceed its token budget and keeps its number, so labels after a dropped item shift; a
row citing a label beyond the pieces found is flagged ``label_gap``. (b) A sentence that
appears word for word in two passages (boilerplate) is given the passage that continues
the previous sentence; two neighbouring items of identical text would merge. (c) Older
rows without ``pack_text`` cannot be checked and are counted as such.

Run: PYTHONPATH=src python scripts/check_answer_order.py [run files...]
"""
from __future__ import annotations

import glob
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

ROLE_RANK = {"main": 0, "qualification": 1, "override": 2}
# Role of the gold provisions after the first, by trap kind.
OTHER_ROLE = {"far_exception": "qualification", "unlinked": "qualification",
              "override_chain": "override", "precedence": "override"}
# a label right after "[", "," or ";": "[E2]", "[E1, E3]", "[E2: 1. Title [TBD] / (6/7)]"
_CITE = re.compile(r"(?<=[\[,;])\s*E(\d+)\b")


def norm(text: str) -> str:
    """Lower case, curly quotes straightened, whitespace collapsed."""
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip().lower()


# ------------------------------------------------------------------ pack items

def segment_pack(pack_text: str, sentences: Iterable[Tuple[str, str]]) -> List[Dict]:
    """Cut ``pack_text`` back into items. ``sentences``: (passage id, sentence text) of
    the room, in any order. Returns [{"passages": [...], "text": ...}] in label order.
    Text that matches no sentence is attached to the current item (it cannot start one)."""
    by_head: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for pid, s in sentences:
        s = s.strip()
        if s:
            by_head[s[:24]].append((pid, s))
    items: List[Dict] = []
    i, n = 0, len(pack_text)
    while i < n:
        if pack_text[i] == " ":
            i += 1
            continue
        best: Optional[str] = None
        cands: List[str] = []
        for pid, s in by_head.get(pack_text[i:i + 24], []):
            if pack_text.startswith(s, i) and (i + len(s) == n or pack_text[i + len(s)] == " "):
                if best is None or len(s) > len(best):
                    best, cands = s, [pid]
                elif s == best:
                    cands.append(pid)
        if best is None:                      # unmatched word: stays with the current item
            j = pack_text.find(" ", i)
            j = n if j < 0 else j
            if not items:
                items.append({"passages": [], "text": ""})
            items[-1]["text"] = (items[-1]["text"] + " " + pack_text[i:j]).strip()
            i = j
            continue
        prev = items[-1]["passages"] if items else []
        same = [p for p in cands if p in prev]
        if same:                              # continues the current item's passage
            items[-1]["passages"] = same
            items[-1]["text"] += " " + best
        else:
            items.append({"passages": list(dict.fromkeys(cands)), "text": best})
        i += len(best)
    return items


# ------------------------------------------------------------------- citations

def cited_labels(answer: str) -> List[int]:
    """Label numbers in order of first appearance."""
    out: List[int] = []
    for m in _CITE.finditer(answer or ""):
        if int(m.group(1)) not in out:
            out.append(int(m.group(1)))
    return out


def case_roles(case: Dict) -> List[Tuple[str, str]]:
    """(provision text, role) for a trap case; [] when the kind has no roles."""
    kind = case.get("tags", {}).get("kind")
    gold = case.get("gold_evidence") or []
    if kind not in OTHER_ROLE or len(gold) < 2:
        return []
    return [(gold[0], "main")] + [(g, OTHER_ROLE[kind]) for g in gold[1:]]


def key_sentence(provision: str) -> str:
    """The provision's longest sentence. A planted provision can have a lead-in ("This
    side letter supplements ...") that the pack quotes as a separate passage or not at
    all; the operative sentence is the long one."""
    parts = re.split(r"(?<=[.;])\s+(?=[A-Z(])", provision.strip())
    return max(parts, key=len) if parts else provision


def label_roles(items: Sequence[Dict], roles: Sequence[Tuple[str, str]]) -> Dict[int, List[str]]:
    """Label number -> roles of the provisions its item holds (its key sentence)."""
    out: Dict[int, List[str]] = {}
    for k, item in enumerate(items, 1):
        have = norm(item["text"])
        got = [role for text, role in roles if norm(key_sentence(text)) and norm(key_sentence(text)) in have]
        if got:
            out[k] = got
    return out


def check(answer: str, items: Sequence[Dict], roles: Sequence[Tuple[str, str]]) -> Dict:
    """Order and citation check of one answer. See the module docstring."""
    lr = label_roles(items, roles)
    out: Dict = {"label_roles": {f"E{k}": v for k, v in lr.items()}, "sequence": [], "eligible": False}
    present = {r for v in lr.values() for r in v}
    if "main" not in present or not present - {"main"}:
        out["reason"] = "pack lacks the main clause or every qualification/override"
        return out
    shared = [k for k, v in lr.items() if "main" in v and len(set(v)) > 1]
    cites = cited_labels(answer)
    out["label_gap"] = bool(cites) and max(cites) > len(items)
    out["eligible"] = True
    out["shared_item"] = bool(shared)
    seq = []
    for k in cites:
        if k in lr:
            seq.append((f"E{k}", min(lr[k], key=ROLE_RANK.get)))
    out["sequence"] = seq
    ranks = [ROLE_RANK[r] for _, r in seq]
    out["main_cited"] = any(r == "main" for _, r in seq)
    out["in_order"] = out["main_cited"] and all(a <= b for a, b in zip(ranks, ranks[1:]))
    out["all_cited"] = all(k in cites for k in lr)
    return out


# ------------------------------------------------------------------------ main

def _rows(path: str) -> List[Dict]:
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:      # a run still writing its last line
            continue
    return rows


def _room(path: str) -> Optional[Tuple[str, str]]:
    m = re.search(r"long_([a-z0-9]+)_([SML])_", Path(path).name)
    return (m.group(1), m.group(2)) if m else None


def run(paths: Sequence[str]) -> List[Dict]:
    from gnn_pruner.tree import tree_from_file

    results = []
    trees: Dict[str, List[Tuple[str, str]]] = {}
    for path in paths:
        room = _room(path)
        if room is None:
            continue
        fam, tier = room
        cases_path = Path(f"eval/long/{fam}_{tier}.jsonl")
        if not cases_path.exists():
            continue
        cases = {c["id"]: c for c in map(json.loads, cases_path.read_text().splitlines()) if c}
        for row in _rows(path):
            case = cases.get(row["id"])
            roles = case_roles(case) if case else []
            rec = {"file": Path(path).name, "id": row["id"], "kind": row.get("kind"), "answer": row.get("answer", "")}
            if not roles:
                continue
            if row.get("abstained") or not row.get("answer"):
                rec.update(eligible=False, reason="abstained")
            elif row.get("pack_text") is None:
                rec.update(eligible=False, reason="no pack_text stored")
            else:
                doc = str((cases_path.parent / case["document"]).resolve())
                if doc not in trees:
                    tree = tree_from_file(doc)
                    trees[doc] = [(p.id, s) for p in tree.passages() for _, s in p.sentences]
                rec.update(check(row["answer"], segment_pack(row["pack_text"], trees[doc]), roles))
            results.append(rec)
    return results


def report(results: Sequence[Dict]) -> str:
    lines = []
    by_file: Dict[str, List[Dict]] = defaultdict(list)
    for r in results:
        by_file[r["file"]].append(r)
    lines.append("| Run | trap rows | checkable | in order | all cited | both | label gap |")
    lines.append("|---|---|---|---|---|---|---|")
    for f, rs in sorted(by_file.items()):
        el = [r for r in rs if r.get("eligible")]
        n = len(el)
        def share(key):
            k = sum(bool(r.get(key)) for r in el)
            return f"{k}/{n}" + (f" ({k / n:.0%})" if n else "")
        both = sum(bool(r.get("in_order") and r.get("all_cited")) for r in el)
        lines.append(f"| {f} | {len(rs)} | {n} | {share('in_order')} | {share('all_cited')} | "
                     f"{both}/{n} | {sum(bool(r.get('label_gap')) for r in el)} |")
        why = Counter(r.get("reason") for r in rs if not r.get("eligible"))
        if why:
            lines.append(f"|  not checkable: {dict(why)} | | | | | | |")
    lines.append("")
    lines.append("By kind (all files): in order / all cited / checkable")
    kinds: Dict[str, List[Dict]] = defaultdict(list)
    for r in results:
        if r.get("eligible"):
            kinds[r["kind"]].append(r)
    for k, rs in sorted(kinds.items()):
        lines.append(f"  {k}: {sum(bool(r['in_order']) for r in rs)} / {sum(bool(r['all_cited']) for r in rs)} / {len(rs)}")
    lines.append("")
    lines.append("Violations:")
    for r in results:
        if r.get("eligible") and not (r["in_order"] and r["all_cited"]):
            what = [] if r["in_order"] else ["order"]
            what += [] if r["all_cited"] else ["uncited " + ",".join(l for l in r["label_roles"]
                                                                     if l not in {s for s, _ in r["sequence"]})]
            lines.append(f"- {r['file']} {r['id']} [{'; '.join(what)}] roles={r['label_roles']} "
                         f"sequence={r['sequence']}\n    {r['answer'][:400]}")
    return "\n".join(lines)


if __name__ == "__main__":
    paths = [a for a in sys.argv[1:] if not a.startswith("--")] or sorted(glob.glob("eval/runs/*certify*.jsonl"))
    res = run(paths)
    print(report(res))
    if "--json" in sys.argv:
        print(json.dumps(res, indent=1))
