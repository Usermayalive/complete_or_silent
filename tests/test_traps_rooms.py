"""T8: extra 100-page trap rooms (traps2_S2, S3, ...) and the room validator.

The synthetic tests build tiny rooms from made-up contracts (no CUAD, no model). The last
test checks the real built rooms when they are present (they are gitignored)."""

import json
from pathlib import Path

import pytest

from gnn_pruner.longbench import Unit

ROOT = Path(__file__).resolve().parents[1]


def _units(n=12, tier="M"):
    """Made-up contracts with numbered sections and enough body blocks to plant into."""
    names = ["Alder", "Birch", "Cedar", "Dogwood", "Elm", "Fir", "Ginkgo", "Hazel", "Ivy", "Juniper", "Kauri", "Larch"]
    out = []
    for i in range(n):
        name = names[i % len(names)] + (str(i) if i >= len(names) else "")
        body = [f"### 1. Scope\n\nThis agreement between {name} and the Customer covers services.",
                "### 2. Fees\n\nThe Customer pays the fees in Schedule 1 within thirty days.",
                "### 3. Term\n\nThe term is three years from the Effective Date.",
                "### 4. Notices\n\nNotices are served in writing at the registered office.",
                "### 5. Records\n\nEach party keeps accurate records of its work."]
        u = Unit(f"k{i}", f"Services Agreement of {name} Corp", body, tier=tier, chars=400 + 100 * (i % 3))
        u.meta["spans"] = {"Change Of Control": []}
        out.append(u)
    return out


def test_extra_room_units_are_disjoint_drawn_from_m_and_leave_the_input_alone():
    from gnn_pruner.certify.traps import extra_room_units
    units = _units(12) + [Unit("s0", "Small Room Contract", ["x"], tier="S", chars=500),
                          Unit("l0", "Large Room Contract", ["x"], tier="L", chars=500)]
    rooms = extra_room_units(seed=3, units=units, pages=(1, 2))          # 3,000 to 6,000 chars a room
    keys = [u.key for room in rooms for u in room]
    assert rooms and len(keys) == len(set(keys))                        # disjoint
    assert all(k.startswith("k") for k in keys)                          # only tier-M contracts
    assert all(u.tier == "S" for room in rooms for u in room)            # relabelled copies ...
    assert all(u.tier == "M" for u in units if u.key.startswith("k"))   # ... the input is unchanged
    for room in rooms:
        assert 3000 <= sum(u.chars for u in room) <= 6000
    # room k does not depend on how many rooms are asked for
    assert [u.key for u in extra_room_units(seed=3, rooms=1, units=units, pages=(1, 2))[0]] == [u.key for u in rooms[0]]


def test_build_rooms_labels_files_ids_and_tags_and_passes_the_validator(tmp_path):
    from gnn_pruner.certify.traps import build_rooms, check
    report, texts, rows = build_rooms(seed=7, rooms=2, name="traps2", units=_units(20), pages=(1, 2),
                                      out_dir=tmp_path, eval_dir=tmp_path)
    assert sorted(texts) == ["S2", "S3"]
    for label in ("S2", "S3"):
        assert (tmp_path / f"traps2_{label}.md").read_text() == texts[label]
        written = [json.loads(l) for l in (tmp_path / f"traps2_{label}.jsonl").read_text().splitlines()]
        assert written == rows[label] and report[f"traps2_{label}"]["questions"] == len(written)
        assert all(f"-{label}-" in r["id"] and r["tags"]["room"] == label for r in written)
        assert all(r["document"].endswith(f"traps2_{label}.md") for r in written)
        assert check(texts[label], written) == []
    ids = [r["id"] for label in rows for r in rows[label]]
    assert len(ids) == len(set(ids))                                     # unique across rooms


def test_build_defaults_are_unchanged_and_tiers_only_renders_without_changing_bytes():
    from gnn_pruner.certify.traps import build
    units = _units(8, tier="S") + _units(8, tier="M")
    for u in units[8:]:
        u.key, u.title = u.key + "m", u.title.replace("Corp", "Group")
    full = build(seed=5, counts={"S": 20, "M": 20}, units=units, write=False, name="traps2")
    only = build(seed=5, counts={"S": 20, "M": 20}, units=units, write=False, name="traps2", tiers=("S",))
    assert set(only[1]) == {"S"} and only[1]["S"] == full[1]["S"] and only[2]["S"] == full[2]["S"]
    assert all("-S-" in r["id"] or "-M-" in r["id"] for r in full[2]["M"])
    assert all("room" not in r["tags"] for r in full[2]["S"])
    assert full[2]["S"][0]["document"].endswith("traps2_S.md")
    with pytest.raises(ValueError):
        build(seed=5, counts={"S": 20, "M": 20}, units=units, write=False, name="traps2", room="S2")


def test_check_catches_broken_rooms():
    from gnn_pruner.certify.traps import build, check
    _, texts, rows = build(seed=7, counts={"S": 20}, units=_units(6, tier="S"), write=False, name="traps2")
    text, good = texts["S"], rows["S"]
    assert check(text, good) == []
    bad = json.loads(json.dumps(good))
    bad[1]["id"] = bad[0]["id"]
    bad[0]["gold_evidence"].append("A sentence that is nowhere in the room.")
    assert any("duplicate id" in p for p in check(text, bad))
    assert any("not in the room" in p for p in check(text, bad))
    no = next(r for r in good if r["tags"]["kind"] == "existence" and not r["answerable"])
    unit = no["tags"]["unit"]
    planted = text.replace(f"## {unit}\n\n", f"## {unit}\n\nThe pattern word change of control appears here.\n\n"
                           "Liquidated damages, most favored nation, non-compete, price restriction and volume "
                           "restriction terms also appear here.\n\n", 1)
    assert any("'no' clause type occurs" in p for p in check(planted, good))
    base = next(r for r in good if r["tags"]["kind"] == "unlinked")
    n = base["tags"]["section"]
    gold = base["gold_evidence"][0]
    moved = text.replace(f"### {n}. Limitation of Liability\n\n{gold}", f"### {n + 900}. Limitation of Liability\n\n{gold}")
    assert any(f"not under Section {n}" in p for p in check(moved, good))


@pytest.mark.parametrize("label", ["S2", "S3", "S4", "S5", "S6"])
def test_built_extra_rooms_pass_the_validator(label):
    from gnn_pruner.certify.traps import check
    room, questions = ROOT / "data" / "longbench" / f"traps2_{label}.md", ROOT / "eval" / "long" / f"traps2_{label}.jsonl"
    if not (room.exists() and questions.exists()):
        pytest.skip("extra trap rooms not built")
    rows = [json.loads(l) for l in questions.read_text().splitlines() if l.strip()]
    assert rows and check(room.read_text(encoding="utf-8"), rows) == []
