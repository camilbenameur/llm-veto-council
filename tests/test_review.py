"""Adversarial checks added after a review: do the other tests really have teeth?"""

from __future__ import annotations

import dataclasses

import pytest

from council_graph_bench import graph, inputs, llm, regression

from test_resume import NFP as _NFP, demo

NFP = int(_NFP)


def _braked(rounds):
    return [r for r in rounds if r.trend and r.trend.get("coefficients")]


def test_the_non_regression_fails_when_a_rule_is_changed(rounds, events, monkeypatch):
    """Mutation check: if the final-target rule ignored the brakes, the replay of the braked rounds must
    disagree with the journal. A test that compared an object with itself would still pass."""
    from arena.perp import trend_council as tc

    braked = _braked(rounds)
    assert braked
    assert all(regression.check_round(r, events).identical for r in braked)  # unmodified: agrees
    monkeypatch.setattr(tc, "final_targets", lambda target_bp, brakes: dict(target_bp))
    assert not any(regression.check_round(r, events).identical for r in braked)  # mutated: disagrees everywhere


def test_no_path_from_start_to_end_avoids_the_risk_node(cfg):
    g = graph.build_graph(cfg, llm.RecordedLLM(NFP)).get_graph()
    edges = [(e.source, e.target) for e in g.edges]

    def reachable(banned: str | None) -> bool:
        seen, todo = set(), ["__start__"]
        while todo:
            n = todo.pop()
            if n in seen or n == banned:
                continue
            seen.add(n)
            todo += [t for s, t in edges if s == n]
        return "__end__" in seen

    assert reachable(None)
    for node in ("risk", "plan"):
        assert not reachable(node), node
    assert any(t == "risk" for _, t in edges)
    # the only way to the order planner is through the risk node (and the approval node behind it)
    assert [s for s, t in edges if t == "plan"] == ["approval"] and [s for s, t in edges if t == "approval"] == ["risk"]


@pytest.mark.parametrize("tamper", ["raise", "flip", "huge"])
def test_the_risk_node_catches_a_rule_that_would_raise_or_flip_a_target(cfg, rounds, events, monkeypatch, tamper):
    """Even if the brake arithmetic were wrong, the orders come from the risk node's output, never above the engine."""
    from arena.perp import trend_council as tc

    rec = next(r for r in rounds if r.round_id == NFP)
    inp = inputs.from_corpus(rec, events)
    mutate = {"raise": lambda t: t * 2, "flip": lambda t: -t, "huge": lambda t: t * 1000}[tamper]
    monkeypatch.setattr(tc, "final_targets", lambda target_bp, brakes: {i: mutate(t) for i, t in target_bp.items()})
    state = graph.Council(cfg, llm.RecordedLLM(NFP)).run(inp)
    risk = state["risk"]
    assert risk["violations"], "the tampered result must be reported"
    for i, t in inp.engine.target_bp.items():
        f = risk["final_bp"][i]
        assert abs(f) <= abs(t) and (f == 0 or (f > 0) == (t > 0)), (i, t, f)
        assert abs(f) <= cfg.policy.max_position_bp
    assert sum(abs(f) for f in risk["final_bp"].values()) <= cfg.policy.max_leverage_bp


def test_a_resume_with_another_snapshot_is_refused(cfg, rounds, events, tmp_path):
    from langgraph.checkpoint.sqlite import SqliteSaver

    rec = next(r for r in rounds if r.round_id == NFP)
    inp = inputs.from_corpus(rec, events)
    with SqliteSaver.from_conn_string(str(tmp_path / "s.sqlite")) as saver:
        c = graph.Council(cfg, llm.RecordedLLM(NFP), checkpointer=saver, approval_threshold_bp=1000)
        assert "__interrupt__" in c.run(inp)  # parked at the approval
        other = dataclasses.replace(inp, snapshot={**inp.snapshot, "tampered": True})
        with pytest.raises(graph.StaleInputs):
            graph.Council(cfg, llm.RecordedLLM(NFP), checkpointer=saver, approval_threshold_bp=1000).run(other)
        with pytest.raises(graph.StaleInputs):
            c.answer(other, True, "someone")
        assert "__interrupt__" in c.run(inp)  # the right inputs still resume the parked round


def test_a_member_checkpointed_before_the_kill_is_not_called_again(tmp_path):
    """Kill during the parallel member step. The members that had already answered (and were checkpointed) are
    not called again; the one in flight is. Only the President is then new."""
    rc, out, seen = demo(tmp_path, "m1", "--crash-at", "controller", "--crash-delay", "1.5")
    assert rc == -9 and sorted(seen) == ["news_watcher", "risk_advocate"]
    rc, out, seen2 = demo(tmp_path, "m2")
    assert rc == 0 and sorted(seen2) == ["controller", "president"]
    rc, ref, _ = demo(tmp_path, "mref", db="fresh.sqlite")
    assert (out["coefficients"], out["final_bp"], out["actions"]) == (ref["coefficients"], ref["final_bp"], ref["actions"])
