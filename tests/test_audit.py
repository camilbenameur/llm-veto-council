from __future__ import annotations

import copy
import json
import random
import time

from llm_veto_council import graph, inputs, llm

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


class Delayed:
    """Wraps an LLM and holds each role back for a given time, to force the order in which the members finish."""

    def __init__(self, inner, delays):
        self.inner, self.delays = inner, delays

    def invoke(self, role, system, user, schema, timeout_s):
        time.sleep(self.delays.get(role, 0.0))
        return self.inner.invoke(role, system, user, schema, timeout_s)


def test_the_trail_does_not_depend_on_the_order_the_members_finished(cfg, rounds, events):
    rec = next(r for r in rounds if r.round_id == NFP)
    inp = inputs.from_corpus(rec, events)
    members = ("news_watcher", "controller", "risk_advocate")
    heads = set()
    for slow_first in (members, members[::-1], (members[1], members[2], members[0])):
        delays = {m: 0.25 * k for k, m in enumerate(slow_first)}
        trail = graph.Council(cfg, Delayed(llm.RecordedLLM(NFP), delays)).run(inp)["audit"]
        assert [e["data"]["member"] for e in trail if e["node"] == "member"] == list(members)  # council order, not finish order
        heads.add(trail[-1]["hash"])
    assert len(heads) == 1


def test_the_chain_is_a_function_of_the_facts_not_of_their_arrival_order():
    facts = [{"stage": s, "order": o, "node": n, "data": {"n": n, "o": o}}
             for s, o, n in ((0, 0, "gate"), (1, 0, "member"), (1, 1, "member"), (1, 2, "member"), (2, 0, "president"))]  # fmt: skip
    expected = graph.chain(7, facts)
    for _ in range(10):
        shuffled = random.sample(facts, len(facts))
        assert graph.chain(7, shuffled) == expected
    swapped = [{**f, "order": 2 - f["order"]} if f["node"] == "member" else f for f in facts]
    assert graph.chain(7, swapped)[-1]["hash"] != expected[-1]["hash"]  # the order of the members is part of the record


def test_the_audit_log_on_disk_is_the_verified_trail(cfg, rounds, events, tmp_path):
    rec = next(r for r in rounds if r.round_id == NFP)
    inp = inputs.from_corpus(rec, events)
    state = graph.Council(cfg, llm.RecordedLLM(NFP), audit_dir=tmp_path / "logs").run(inp)
    path = tmp_path / "logs" / f"{NFP}.jsonl"
    lines = path.read_text().splitlines()
    on_disk = [json.loads(line) for line in lines]
    assert on_disk == state["audit"] and graph.verify_chain(on_disk)
    on_disk[3]["data"]["cost_uusd"] = 0  # a line edited after the fact
    assert not graph.verify_chain(on_disk)
    assert not graph.verify_chain([json.loads(line) for line in lines[1:]])  # the first line removed
    assert not graph.verify_chain([json.loads(line) for i, line in enumerate(lines) if i != 4])  # one in the middle removed


def test_no_audit_dir_means_nothing_is_written(cfg, rounds, events, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rec = next(r for r in rounds if r.round_id == NFP)
    graph.Council(cfg, llm.RecordedLLM(NFP)).run(inputs.from_corpus(rec, events))
    assert list(tmp_path.iterdir()) == []
