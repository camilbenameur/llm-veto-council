"""Time budget, brake expiry, rebalance band and the order parser's veto: the boundaries, on inline scenarios.
Where the hand-written council has the same rule, both must agree."""

from __future__ import annotations

import dataclasses

import pytest
from arena.perp import agent as arena_agent
from arena.perp.agent import INSTRUMENTS as I
from arena.perp.trend_council import MIN_CALL_S

from llm_veto_council import graph, llm as llmmod, outcome

from conftest import build, make_spec

SAME = outcome.DECISION_FIELDS + outcome.BEHAVIOUR_FIELDS


class Spy:
    """A scripted model that remembers the time it was given for each call."""

    def __init__(self, inner: llmmod.FakeLLM) -> None:
        self.inner, self.timeouts = inner, {}

    @property
    def calls(self):
        return self.inner.calls

    def invoke(self, role, system, user, schema, timeout_s):
        self.timeouts[role] = timeout_s
        return self.inner.invoke(role, system, user, schema, timeout_s)


def graph_run(cfg, base, spec):
    inp, fake = build(spec, base, 0)
    spy = Spy(fake)
    state = graph.Council(cfg, spy).run(inp)
    return state["result"]["trend"], spy


def both_agree(cfg, base, spec):
    inp, fake = build(spec, base, 0)
    hw = outcome.run_handwritten(inp, fake, cfg)
    inp2, fake2 = build(spec, base, 0)
    g, _ = outcome.run_graph(graph.Council(cfg, fake2), inp2, fake2)
    assert hw.diff(g, SAME) == []
    return hw, g


# ---------------------------------------------------------------------------------------- time before the spot cycle

TARGET = {I[0]: 2000}


@pytest.mark.parametrize("left, called", [(2 * MIN_CALL_S, True), (2 * MIN_CALL_S - 0.01, False), (MIN_CALL_S, False)])
def test_the_members_get_half_the_time_left_and_are_not_called_below_the_minimum(cfg, base, left, called):
    trend, spy = graph_run(cfg, base, make_spec(TARGET, time_left_s=left))
    assert trend["council_called"] is called and (trend["council_off"] == "spot_cycle") is (not called)
    assert (len(spy.calls) == 4) is called
    if called:
        assert spy.timeouts["controller"] == left / 2 == MIN_CALL_S


def test_the_members_time_is_capped_by_the_config_and_the_president_gets_all_the_time_left(cfg, base):
    trend, spy = graph_run(cfg, base, make_spec(TARGET, time_left_s=100.0))
    assert spy.timeouts["controller"] == 50.0 and spy.timeouts["president"] == 100.0
    _, spy = graph_run(cfg, base, make_spec(TARGET, time_left_s=1000.0))
    assert spy.timeouts["controller"] == cfg.member_timeout_s and spy.timeouts["president"] == cfg.president_timeout_s
    _, spy = graph_run(cfg, base, make_spec(TARGET))  # no deadline
    assert spy.timeouts["controller"] == cfg.member_timeout_s


@pytest.mark.parametrize("left, called", [(45.0, True), (35.0, False)])
def test_the_hand_written_council_draws_the_same_line(cfg, base, left, called):
    hw, g = both_agree(cfg, base, make_spec(TARGET, time_left_s=left))
    assert hw.council_called is g.council_called is called


def test_a_president_with_less_than_the_minimum_is_not_called(cfg, base):
    short = dataclasses.replace(cfg, president_timeout_s=MIN_CALL_S - 1)
    trend, spy = graph_run(short, base, make_spec(TARGET))
    assert trend["council_called"] and spy.calls and "president" not in spy.calls
    assert trend["president_ok"] is False and trend["president_error"] == "president: not called, the spot cycle is too close"
    hw, g = both_agree(short, base, make_spec(TARGET))
    assert hw.president_error == g.president_error and "president" not in hw.calls


# ---------------------------------------------------------------------------------------- brake expiry


@pytest.mark.parametrize("offset, kept", [(-1, False), (0, False), (1, True)])
def test_a_prior_brake_is_in_force_strictly_until_its_expiry(cfg, base, offset, kept):
    prior = {I[0]: {"c": "0.5", "until_ts_offset": offset, "why": "earlier brake"}}
    hw, g = both_agree(cfg, base, make_spec(TARGET, kind="veto", prior=prior))
    assert (I[0] in g.coefficients) is kept and (I[0] in hw.coefficients) is kept


# ---------------------------------------------------------------------------------------- the rebalance band


@pytest.mark.parametrize("gap, moves", [(499, False), (500, False), (501, True)])
def test_a_gap_equal_to_the_band_gives_no_order_and_adds_no_exposure(cfg, base, gap, moves):
    assert cfg.trend.rebalance_band_bp == 500
    spec = make_spec({I[0]: 1000 + gap}, exposure_bp={I[0]: 1000})
    inp, fake = build(spec, base, 0)
    state = graph.Council(cfg, fake).run(inp)
    assert state["risk"]["increase_bp"] == (gap if moves else 0)
    assert bool(state["result"]["decision"]["actions"]) is moves
    both_agree(cfg, base, spec)


# ---------------------------------------------------------------------------------------- the order parser


def test_orders_that_arenas_parser_refuses_are_never_emitted(cfg, base, monkeypatch):
    spec = make_spec({I[0]: 2000, I[1]: -2000})
    inp, fake = build(spec, base, 0)
    free = graph.Council(cfg, fake).run(inp)["result"]
    assert len(free["decision"]["actions"]) == 2 and free["blocked_by_order_parser"] is None

    refusal = "invalid decision: actions: a list of 0 to 12 elements is expected"
    monkeypatch.setattr(arena_agent, "parse_decision", lambda *a, **k: (None, refusal, []))
    inp, fake = build(spec, base, 0)
    state = graph.Council(cfg, fake).run(inp)
    res = state["result"]
    assert res["decision"]["actions"] == [] and res["blocked_by_order_parser"] == refusal
    assert [e["data"]["blocked"] for e in state["audit"] if e["node"] == "plan"] == [refusal]
