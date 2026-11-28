"""Baseline B4: the Certify-style sufficiency reader. No network, no model."""

from gnn_pruner.baselines.sufficiency import (ABSTAIN, GOAL, SUFFICIENT, SufficiencyReader, horn_closure,
                                              requirements)
from gnn_pruner.document_graph import DocumentGraph
from gnn_pruner.tree import build_tree

ROOM = """# Supply Agreement of Northwind Corp

## 41. Liability

The total liability of Halvorsen Atlas Ltd under this Agreement shall not exceed 200,000 USD.

## 42. Fraud

The limitations of liability set out above shall not apply to losses arising from fraud of Halvorsen Atlas Ltd.

## 43. Notices

Notices shall be sent in writing to the addresses set out in Section 7.

# Amendment No. 1 to the Supply Agreement of Northwind Corp

Section 41 of the Supply Agreement of Northwind Corp is hereby deleted and replaced in its entirety with the following: the total liability of Halvorsen Atlas Ltd under this Agreement shall not exceed 750,000 USD.

# Licence Agreement of Southgate Inc

## 9. Liability

The total liability of Quintrell Meridian GmbH under this Agreement shall not exceed 100,000 USD.
"""
QUESTION = "What is the maximum liability of Halvorsen Atlas Ltd under the Supply Agreement of Northwind Corp?"


def room():
    return build_tree(DocumentGraph.from_text(ROOM, title="test room"))


def sid_with(tree, text):
    return next(sid for p in tree.passages() for sid, t in p.sentences if text in t)


def test_requirements_split_scope_entity_and_attribute():
    tree = room()
    rs = requirements(tree, QUESTION)
    kinds = {r.kind: r for r in rs.requirements}
    assert set(kinds) == {"scope", "entity", "attribute"}
    assert {"halvorsen", "ltd"} <= set(kinds["entity"].words)
    assert "liability" in kinds["attribute"].words
    assert "northwind" in kinds["scope"].words
    assert rs.rules == [(tuple(rs.atoms()), GOAL)]


def test_horn_closure_derives_the_goal_only_when_every_atom_holds():
    rules = [(("a", "b"), "c"), (("c",), GOAL)]
    assert GOAL in horn_closure({"a", "b"}, rules)
    assert GOAL not in horn_closure({"a"}, rules)


def test_attribute_needs_a_value_not_a_section_number():
    tree = room()
    rs = requirements(tree, QUESTION)
    reader = SufficiencyReader(tree)
    fraud = reader.satisfies(sid_with(tree, "fraud of Halvorsen"), rs)
    assert "attribute" not in fraud and any(a.startswith("entity") for a in fraud)
    assert "attribute" in reader.satisfies(sid_with(tree, "shall not exceed 200,000 USD"), rs)


def test_seeded_reader_stops_on_the_base_clause_and_certifies_it():
    """The stopping rule this baseline is about: the base clause covers every requirement,
    so the reader certifies without ever reading the amendment that replaced it."""
    tree = room()
    base = sid_with(tree, "shall not exceed 200,000 USD")
    amendment = sid_with(tree, "750,000 USD")
    res = SufficiencyReader(tree).run(QUESTION, lambda text, sid: True, seeds=[base])
    assert res.certificate == SUFFICIENT and res.read == 0
    assert res.evidence == [base] and amendment not in res.evidence
    assert "SUFFICIENT" in res.text()


def test_retrieval_reader_skips_rejected_sentences_and_stops_when_sufficient():
    tree = room()
    amendment = sid_with(tree, "750,000 USD")
    res = SufficiencyReader(tree).run(QUESTION, lambda text, sid: sid == amendment)
    assert res.certificate == SUFFICIENT
    assert res.evidence == [amendment] and res.read >= 1
    assert any(sid == amendment and ok for sid, ok, _ in res.trail)


def test_reader_abstains_when_requirements_stay_open():
    tree = room()
    res = SufficiencyReader(tree, budget=5).run(QUESTION, lambda text, sid: False)
    assert res.certificate == ABSTAIN and res.read <= 5 and not res.evidence
    assert set(res.open) == set(requirements(tree, QUESTION).atoms())
    assert "ABSTAIN" in res.text()


def test_out_of_scope_cap_does_not_satisfy_the_scope():
    tree = room()
    rs = requirements(tree, QUESTION)
    other = SufficiencyReader(tree).satisfies(sid_with(tree, "Quintrell Meridian"), rs)
    assert "scope" not in other
