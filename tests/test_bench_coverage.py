"""The audit checklist of the bench is computed from a real run: breaking a capability lowers the count."""

from __future__ import annotations

import pytest

from llm_veto_council import bench, graph, inputs

NFP = 1796387400


@pytest.fixture(scope="module")
def nfp(rounds, events):
    rec = next(r for r in rounds if r.round_id == NFP)
    return rec, inputs.from_corpus(rec, events)


def count(cfg, nfp):
    rows = bench.coverage(cfg, *nfp)
    return {q["question"]: q for q in rows}, sum(q["graph"] for q in rows), sum(q["handwritten"] for q in rows)


def test_the_graph_answers_12_questions_and_the_hand_written_council_7(cfg, nfp):
    rows, g, h = count(cfg, nfp)
    assert (g, h) == (12, 7)
    assert {" ".join(q.split()[:3]) for q, r in rows.items() if not r["handwritten"]} == {
        "Which brakes were", "Which deterministic policy", "Was a human", "Is the record", "Can the round"}


def test_a_chain_that_does_not_verify_lowers_the_count(cfg, nfp, monkeypatch):
    monkeypatch.setattr(graph, "verify_chain", lambda entries: False)
    rows, g, _ = count(cfg, nfp)
    assert g == 10 and not rows["Is the record of the round tamper-evident (hash chain)?"]["graph"]  # the resume check needs the chain too


def test_a_chain_that_accepts_an_edited_trail_lowers_the_count(cfg, nfp, monkeypatch):
    monkeypatch.setattr(graph, "verify_chain", lambda entries: True)
    rows, g, _ = count(cfg, nfp)
    assert g == 11 and not rows["Is the record of the round tamper-evident (hash chain)?"]["graph"]


def test_an_approval_that_never_completes_lowers_the_count(cfg, nfp, monkeypatch):
    monkeypatch.setattr(graph.Council, "answer", lambda self, i, approved, approver: self.run(i))  # still parked
    rows, g, _ = count(cfg, nfp)
    assert g == 10
    assert not rows["Was a human asked, who answered, what?"]["graph"] and not rows["Can the round be resumed from the state after each step?"]["graph"]


def test_a_graph_that_forgets_the_members_prompts_lowers_the_count(cfg, nfp, monkeypatch):
    real = graph.Council.run

    def without_persona(self, i):
        state = real(self, i)
        for e in state.get("audit", []):
            e["data"].pop("persona_sha256", None)
        return state

    monkeypatch.setattr(graph.Council, "run", without_persona)
    rows, g, _ = count(cfg, nfp)
    assert not rows["Which prompt text did each member run (hash)?"]["graph"] and g < 12
