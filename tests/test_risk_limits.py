"""The risk node's deterministic limits, driven through the whole graph with inline scenarios."""

from __future__ import annotations

import pytest
from arena.perp.agent import INSTRUMENTS

from llm_veto_council import graph, outcome

from conftest import build, make_spec


def run(cfg, base, spec):
    inp, fake = build(spec, base, 0)
    out, state = outcome.run_graph(graph.Council(cfg, fake), inp, fake)
    return out, state


@pytest.mark.parametrize("sign", [1, -1], ids=["long", "short"])
def test_the_gross_leverage_limit_scales_every_contract_down(cfg, base, sign):
    """Each contract is under max_position_bp, together they are over max_leverage_bp: only the leverage clamp acts."""
    each = cfg.policy.max_position_bp * 3 // 5
    assert each <= cfg.policy.max_position_bp < each * len(INSTRUMENTS)
    assert each * len(INSTRUMENTS) > cfg.policy.max_leverage_bp
    out, state = run(cfg, base, make_spec({i: sign * each for i in INSTRUMENTS}))
    assert [v["check"] for v in state["risk"]["violations"]] == ["max_leverage_bp"]
    assert state["risk"]["violations"][0]["gross"] == each * len(INSTRUMENTS)
    final = out.final_bp
    assert sum(abs(f) for f in final.values()) <= cfg.policy.max_leverage_bp
    assert all(f * sign > 0 and abs(f) < each for f in final.values())  # same direction, every contract smaller


def test_the_leverage_clamp_never_leaves_a_short_book_above_the_limit(cfg, base):
    """Floor division rounds a negative number away from zero: -1 * limit // gross may add a basis point per short."""
    lim = cfg.policy.max_leverage_bp
    shorts = dict(zip(INSTRUMENTS, (-30001, -29999, -20003, -19997, -7)))  # gross 100007: floor rounding gives 100001
    out, _ = run(cfg, base, make_spec(shorts))
    assert sum(abs(f) for f in out.final_bp.values()) <= lim
    longs = {i: -t for i, t in shorts.items()}
    out, _ = run(cfg, base, make_spec(longs))
    assert sum(abs(f) for f in out.final_bp.values()) <= lim


def test_a_book_within_the_limits_is_left_alone(cfg, base):
    each = cfg.policy.max_leverage_bp // len(INSTRUMENTS)
    out, state = run(cfg, base, make_spec({i: -each for i in INSTRUMENTS}))
    assert state["risk"]["violations"] == [] and set(out.final_bp.values()) == {-each}
