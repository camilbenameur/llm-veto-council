"""The human approval gate, in process: the threshold, what counts as an approval, and what a refusal leaves."""

from __future__ import annotations

import pytest
from arena.perp.agent import INSTRUMENTS as I
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from llm_veto_council import graph

from conftest import build, make_spec

OPENING = {I[0]: 3000}  # one contract, flat account: the round would add 3000 bp


@pytest.fixture()
def saver(tmp_path):
    with SqliteSaver.from_conn_string(str(tmp_path / "approval.sqlite")) as s:
        yield s


def parked(cfg, base, saver, spec, threshold):
    inp, fake = build(spec, base, 0)
    council = graph.Council(cfg, fake, checkpointer=saver, approval_threshold_bp=threshold)
    return council, inp, council.run(inp)


def resume_with(council, inp, payload):
    """Resume the parked round with a raw payload (`Council.answer` always builds a well-formed one)."""
    config, _ = council._config(inp)
    return council.graph.invoke(Command(resume=payload), config, durability="sync")


# ---------------------------------------------------------------------------------------- the threshold


def test_the_threshold_is_exclusive_an_increase_equal_to_it_is_not_asked(cfg, base, saver):
    spec = make_spec(OPENING)
    _, _, state = parked(cfg, base, saver, spec, 3000)
    assert "__interrupt__" not in state and state["risk"]["increase_bp"] == 3000 and not state["risk"]["needs_approval"]
    assert state["approval"] is None


@pytest.mark.parametrize("threshold, asked", [(2999, True), (3000, False), (3001, False), (0, True)])
def test_one_basis_point_either_side_of_the_threshold(cfg, base, saver, threshold, asked):
    _, _, state = parked(cfg, base, saver, make_spec(OPENING), threshold)
    assert ("__interrupt__" in state) is asked


def test_without_a_threshold_nobody_is_ever_asked(cfg, base, saver):
    _, _, state = parked(cfg, base, saver, make_spec({i: 40000 for i in I[:2]}), None)
    assert "__interrupt__" not in state and state["risk"]["threshold_bp"] is None and not state["risk"]["needs_approval"]


# ---------------------------------------------------------------------------------------- what is an approval

GOOD = {"approved": True, "approver": "alice"}
NOT_AN_APPROVAL = [
    pytest.param({"approved": True, "approver": "   "}, id="approver-blank"),
    pytest.param({"approved": True, "approver": ""}, id="approver-empty"),
    pytest.param({"approved": True}, id="approver-missing"),
    pytest.param({"approved": True, "approver": None}, id="approver-none"),
    pytest.param({"approved": "yes", "approver": "alice"}, id="approved-yes"),
    pytest.param({"approved": "false", "approver": "alice"}, id="approved-false-string"),
    pytest.param({"approved": 1, "approver": "alice"}, id="approved-one"),
    pytest.param({"approved": None, "approver": "alice"}, id="approved-none"),
    pytest.param({"approver": "alice"}, id="approved-missing"),
    pytest.param({"approved": False, "approver": "alice"}, id="refused"),
    pytest.param(True, id="not-a-dict"),
    pytest.param("approve", id="a-string"),
]


def test_a_named_approver_and_approved_true_open_the_position(cfg, base, saver):
    council, inp, state = parked(cfg, base, saver, make_spec(OPENING), 1000)
    assert "__interrupt__" in state
    out = resume_with(council, inp, GOOD)
    assert out["approval"] == {"required": True, "approved": True, "approver": "alice"}
    assert out["result"]["trend"]["final_bp"][I[0]] == 3000 and [a["action"] for a in out["result"]["decision"]["actions"]] == ["open_long"]


@pytest.mark.parametrize("payload", NOT_AN_APPROVAL)
def test_anything_short_of_a_named_true_approval_is_a_refusal(cfg, base, saver, payload):
    council, inp, _ = parked(cfg, base, saver, make_spec(OPENING), 1000)
    out = resume_with(council, inp, payload)
    assert out["approval"]["required"] and out["approval"]["approved"] is False
    assert out["result"]["decision"]["actions"] == [] and out["result"]["trend"]["final_bp"][I[0]] == 0
    assert graph.verify_chain(out["audit"])


# ---------------------------------------------------------------------------------------- a refusal with positions

# contract: (engine target, current exposure) -> what a refusal leaves, and what the round would have added
BOOK = {
    I[0]: (2000, 3000),  # same direction, smaller: a reduction needs no approval and is kept
    I[1]: (5000, 0),  # flat: nothing may be opened
    I[2]: (4000, 2000),  # same direction, larger: stays at the current position
    I[3]: (-3000, 2000),  # sign flip: closed, not reversed
    I[4]: (-4000, -2000),  # a short, same direction, larger: stays at the current position
}
KEPT = {I[0]: 2000, I[1]: 0, I[2]: 2000, I[3]: 0, I[4]: -2000, I[5]: 0}
ADDED = 0 + 5000 + 2000 + 3000 + 2000  # a flip counts the whole new position, not the difference of sizes


def book_spec():
    return make_spec({i: t for i, (t, _) in BOOK.items()}, exposure_bp={i: c for i, (_, c) in BOOK.items()})


def test_the_increase_counts_a_sign_flip_as_a_whole_new_position(cfg, base, saver):
    _, _, state = parked(cfg, base, saver, book_spec(), 1000)
    assert state["__interrupt__"][0].value["increase_bp"] == ADDED


def test_a_refusal_keeps_what_reduces_and_never_adds_or_flips(cfg, base, saver):
    council, inp, _ = parked(cfg, base, saver, book_spec(), 1000)
    out = council.answer(inp, False, "bob")
    final = out["result"]["trend"]["final_bp"]
    assert final == KEPT
    for i, f in final.items():  # the invariant itself: never farther from zero than the position, never across it
        c = BOOK[i][1] if i in BOOK else 0
        assert abs(f) <= abs(c) and (f == 0 or (f > 0) == (c > 0)), i
    assert {(a["instrument"], a["action"]) for a in out["result"]["decision"]["actions"]} == {(I[0], "reduce"), (I[3], "close")}


def test_an_approval_keeps_the_whole_book(cfg, base, saver):
    council, inp, _ = parked(cfg, base, saver, book_spec(), 1000)
    out = council.answer(inp, True, "bob")
    assert out["result"]["trend"]["final_bp"] == {**{i: t for i, (t, _) in BOOK.items()}, I[5]: 0}
