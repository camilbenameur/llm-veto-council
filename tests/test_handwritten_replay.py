"""The hand-written Trend Council (arena's own functions, unchanged), fed the recorded replies of the model
calls, finds again exactly what the journal recorded: coefficients, final_bp, actions, message hashes."""

from __future__ import annotations

import pytest

from council_graph_bench import corpus, regression


@pytest.fixture(scope="module")
def checks():
    return regression.run_all()


def test_corpus_is_the_frozen_one():
    man = corpus.manifest()
    assert man["n_rounds"] == 102
    assert len(corpus.rounds()) == 102


def test_every_message_hash_is_reproduced(checks):
    assert [c.round_id for c in checks if not c.message_ok] == []


def test_every_journaled_decision_is_reproduced(checks):
    s = regression.summary(checks)
    assert s["not_identical"] == []
    assert s["identical_on_all_fields_but_justification_order"] == s["rounds_with_journaled_decision"]


def test_the_round_without_decision_is_the_interrupted_one(checks):
    s = regression.summary(checks)
    assert s["rounds_without_decision"] == [1796601600]
