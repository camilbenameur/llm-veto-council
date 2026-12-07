"""Fault injection: nothing raises, and the fallbacks of arena's rules hold in the graph."""

from __future__ import annotations

import pytest

from council_graph_bench import graph, llm, outcome

from conftest import build


def run(cfg, base, specs, name):
    k, sp = next((k, s) for k, s in enumerate(specs) if s["id"].endswith(name))
    inp, fake = build(sp, base, k)
    out, state = outcome.run_graph(graph.Council(cfg, fake), inp, fake)
    return inp, out, state


def test_president_timeout_in_a_bar_round_means_engine_alone(cfg, base, specs):
    inp, out, _ = run(cfg, base, specs, "timeout_president_bar")
    assert out.coefficients == {} and not out.president_ok and "timeout after 150.0 s" in out.president_error
    assert out.final_bp == inp.engine.target_bp


def test_president_timeout_in_a_veto_round_keeps_the_brakes_in_force(cfg, base, specs):
    inp, out, _ = run(cfg, base, specs, "timeout_president_veto_keeps_prior")
    assert list(out.coefficients) == list(inp.prior) and not out.president_ok


def test_a_veto_round_never_raises_a_coefficient(cfg, base, specs):
    for name in ("veto_only_lower",):
        for k, sp in enumerate(specs):
            if sp["category"] != name:
                continue
            inp, fake = build(sp, base, k)
            out, _ = outcome.run_graph(graph.Council(cfg, fake), inp, fake)
            (inst, old), = inp.prior.items()
            assert out.coefficients[inst]["c"] in ("0", "0.5")
            assert {"0": 0, "0.5": 1}[out.coefficients[inst]["c"]] <= old.halves


def test_a_member_down_does_not_stop_the_round(cfg, base, specs):
    for name in ("member_down_exception", "member_down_error_result", "member_down_no_result"):
        _, out, _ = run(cfg, base, specs, name)
        assert sum(1 for _, e in out.members if e) == 1 and out.president_ok, name
    _, out, _ = run(cfg, base, specs, "all_members_down_president_still_brakes")
    assert all(e for _, e in out.members) and out.president_ok and len(out.coefficients) == 2


@pytest.mark.parametrize("name", ["not_an_object", "wrong_keys", "coefficient_0_3"])
def test_a_malformed_member_output_is_dropped(cfg, base, specs, name):
    _, out, _ = run(cfg, base, specs, f"malformed_member_{name}")
    assert sum(1 for _, e in out.members if e) == (1 if name != "coefficient_0_3" else 0)
    assert out.coefficients == {}


@pytest.mark.parametrize("name", ["validity_9", "not_an_object"])
def test_a_malformed_president_output_means_engine_alone(cfg, base, specs, name):
    _, out, _ = run(cfg, base, specs, f"malformed_president_{name}")
    assert not out.president_ok and out.coefficients == {} and out.president_error.startswith("invalid decision")


def test_spot_cycle_too_close_means_no_call_at_all(cfg, base, specs):
    k, sp = next((k, s) for k, s in enumerate(specs) if s["id"].endswith("spot_cycle_too_close"))
    inp, fake = build(sp, base, k)
    out, _ = outcome.run_graph(graph.Council(cfg, fake), inp, fake)
    assert out.council_off == "spot_cycle" and fake.calls == []


def test_the_risk_node_clamps_a_target_above_the_policy(cfg, base, specs):
    _, out, state = run(cfg, base, specs, "policy_breach_position_limit")
    assert max(out.final_bp.values()) == cfg.policy.max_position_bp
    assert state["risk"]["violations"][0]["check"] == "max_position_bp"


def test_an_invalid_coefficient_is_dropped_alone_and_the_contract_keeps_1(cfg, base, specs):
    _, out, _ = run(cfg, base, specs, "malformed_president_coefficient_1_5")
    assert out.president_ok and out.coefficients == {}
