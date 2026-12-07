from __future__ import annotations

import copy

from council_graph_bench import graph, inputs, llm

NFP = 1796387400


def test_the_audit_trail_is_chained_and_tamper_evident(cfg, rounds, events):
    rec = next(r for r in rounds if r.round_id == NFP)
    inp = inputs.from_corpus(rec, events)
    state = graph.Council(cfg, llm.RecordedLLM(NFP)).run(inp)
    trail = state["audit"]
    assert [e["node"] for e in trail] == ["gate", "member", "member", "member", "president", "resolve", "risk", "approval", "plan"]
    assert graph.verify_chain(trail)
    bad = copy.deepcopy(trail)
    bad[4]["data"]["decision"]["validity_h"] = 1
    assert not graph.verify_chain(bad)
    assert not graph.verify_chain(trail[1:])


def test_the_trail_does_not_depend_on_the_order_the_members_finished(cfg, rounds, events):
    rec = next(r for r in rounds if r.round_id == NFP)
    inp = inputs.from_corpus(rec, events)
    hashes = {graph.Council(cfg, llm.RecordedLLM(NFP)).run(inp)["audit"][-1]["hash"] for _ in range(5)}
    assert len(hashes) == 1
