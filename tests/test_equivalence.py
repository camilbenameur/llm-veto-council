"""The graph decides what the hand-written council decides: on the 102 recorded rounds and on 30 synthetic ones."""

from __future__ import annotations

import pytest

from llm_veto_council import graph, inputs, llm, outcome

from conftest import build

KNOWN_TEXT_DIFF = {1796601600: {"president_error"}}  # the interrupted round: OSError text of the CLI runner vs a generic crash text


@pytest.fixture(scope="module")
def corpus_pairs(cfg, rounds, events):
    out = []
    for rec in rounds:
        inp = inputs.from_corpus(rec, events)
        a = outcome.run_handwritten(inp, llm.RecordedLLM(rec.round_id), cfg)
        replay = llm.RecordedLLM(rec.round_id)
        b, state = outcome.run_graph(graph.Council(cfg, replay), inp, replay)
        out.append((rec, a, b, state))
    return out


def test_graph_equals_handwritten_on_every_recorded_round(corpus_pairs):
    for rec, a, b, _ in corpus_pairs:
        assert set(a.diff(b)) == KNOWN_TEXT_DIFF.get(rec.round_id, set()), rec.round_id


def test_graph_finds_the_journaled_decision(corpus_pairs):
    n = 0
    for rec, _, b, _ in corpus_pairs:
        if rec.decision is None:
            continue
        t = rec.trend
        assert b.coefficients == t["coefficients"] and b.final_bp == t["final_bp"], rec.round_id
        assert (b.council_called, b.council_off, b.president_ok) == (t["council_called"], t["council_off"], t["president_ok"])
        n += 1
    assert n == 101


def test_graph_prompts_are_the_journaled_prompts(corpus_pairs):
    """The member message the graph builds hashes to the journaled message_sha256 (the same input as production)."""
    n = 0
    for rec, _, _, state in corpus_pairs:
        for e in state["audit"]:
            if e["node"] == "member":
                assert e["data"]["message_sha256"] == rec.payload["message_sha256"], rec.round_id
                n += 1
    assert n == 88 * 3  # 87 decided rounds + the interrupted one (its members were called)


def test_graph_equals_handwritten_on_synthetic_scenarios(cfg, base, specs):
    assert len(specs) == 30
    diffs = {}
    for k, sp in enumerate(specs):
        inp, fa = build(sp, base, k)
        _, fb = build(sp, base, k)
        a = outcome.run_handwritten(inp, fa, cfg)
        b, _ = outcome.run_graph(graph.Council(cfg, fb), inp, fb)
        if a.diff(b):
            diffs[sp["id"]] = a.diff(b)
    # the one designed difference: the risk node clamps a target above arena's max_position_bp
    assert diffs == {"S30-policy_breach_position_limit": ["final_bp"]}
