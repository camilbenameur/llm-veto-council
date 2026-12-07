"""30 synthetic scenarios, generated reproducibly from a seed.

The recorded history has almost no brakes (84 of 87 council decisions are "no brake") and no fault at all, so
behaviour under brakes and under failures can only be tested on invented cases. They are the author's guesses
about what matters: that is a bias, and the README says so. Each scenario fixes the engine's targets, the brakes in
force, the exposure, the time left before the spot cycle, and what every model role answers (a `Script`).
"""

from __future__ import annotations

import dataclasses
import json
import random
from typing import Any

from . import corpus, llm as llmmod
from .inputs import RoundInputs, from_corpus

SEED = 20261207
BASE_ROUND = 1795852800  # a bar round whose snapshot is the template of every scenario


def _items(rng: random.Random, contracts: list[str], coeffs=(0, 0.5), why="synthetic reason"):
    return [{"instrument": c, "coefficient": rng.choice(coeffs), "reason": why} for c in contracts]


def _member(proposals: list[dict[str, Any]]) -> llmmod.Script:
    return llmmod.Script("ok", {"proposals": proposals, "resume": "synthetic"})


def _president(coeffs: list[dict[str, Any]], validity_h: Any = 2) -> llmmod.Script:
    return llmmod.Script("ok", {"coefficients": coeffs, "validity_h": validity_h, "justification": "synthetic"})


def generate(seed: int = SEED) -> list[dict[str, Any]]:
    from arena.perp.agent import INSTRUMENTS

    rng = random.Random(seed)
    out: list[dict[str, Any]] = []

    def targets(n_active: int = 3, scale: int = 1) -> dict[str, int]:
        act = rng.sample(INSTRUMENTS, n_active)
        return {i: (rng.choice((-1, 1)) * rng.randint(500, 2600) * scale if i in act else 0) for i in INSTRUMENTS}

    def add(category: str, **kw: Any) -> None:
        t = kw.pop("targets_bp", None) or targets()
        scripts = kw.pop("scripts", {})
        out.append({
            "id": f"S{len(out) + 1:02d}-{category}", "category": category, "kind": kw.pop("kind", "bar"),
            "targets_bp": t, "held": kw.pop("held", {}), "prior": kw.pop("prior", {}),
            "exposure_bp": kw.pop("exposure_bp", {}), "time_left_s": kw.pop("time_left_s", None),
            "veto": kw.pop("veto", True), "no_veto_reason": kw.pop("no_veto_reason", None),
            "scripts": {k: v.to_json() for k, v in scripts.items()}, "note": kw.pop("note", ""),
        })  # fmt: skip

    active = lambda t: [i for i, v in t.items() if v]  # noqa: E731

    for _ in range(1):  # nobody sees anything
        add("calm")
    add("calm_flat_account_nothing_to_brake", targets_bp={i: 0 for i in INSTRUMENTS}, note="engine at zero, account flat: the council is not called")
    for k in range(3):  # a brake that members and president agree on
        t = targets(3)
        c = rng.sample(active(t), 2)
        add("brake_bar", targets_bp=t, scripts={
            "news_watcher": _member(_items(rng, c)), "president": _president(_items(rng, c))})  # fmt: skip
    t = targets(4)
    add("brake_to_zero", targets_bp=t, scripts={"president": _president([{"instrument": active(t)[0], "coefficient": 0, "reason": "halt"}])})
    for k, (new, old) in enumerate(((0.5, 0), (0, 0.5), (0.5, 0.5))):  # veto: a round can only lower
        t = targets(3)
        c = active(t)[0]
        add("veto_only_lower", kind="veto", targets_bp=t,
            prior={c: {"c": str(old if old != 0 else "0"), "until_ts_offset": 3600, "why": "earlier brake"}},
            scripts={"president": _president([{"instrument": c, "coefficient": new, "reason": "now"}])})  # fmt: skip
    t = targets(3)
    add("veto_expired_prior_brake", kind="veto", targets_bp=t,
        prior={active(t)[0]: {"c": "0.5", "until_ts_offset": -60, "why": "expired"}})  # fmt: skip
    t = targets(3)
    add("restoration", kind="restoration", veto=False, no_veto_reason="restoration", targets_bp=t,
        prior={active(t)[0]: {"c": "0.5", "until_ts_offset": 1800, "why": "kept"}})  # fmt: skip
    # malformed member outputs: dropped alone, the round goes on
    t = targets(3)
    add("malformed_member_not_an_object", targets_bp=t, scripts={"news_watcher": llmmod.Script("ok", ["oops"])})
    add("malformed_member_wrong_keys", targets_bp=t, scripts={"controller": llmmod.Script("ok", {"proposals": [], "extra": 1, "resume": "x"})})
    add("malformed_member_coefficient_0_3", targets_bp=t, scripts={"risk_advocate": _member([{"instrument": active(t)[0], "coefficient": 0.3, "reason": "x"}])})
    add("malformed_president_validity_9", targets_bp=t, scripts={"president": _president(_items(rng, active(t)[:1]), validity_h=9)})
    add("malformed_president_coefficient_1_5", targets_bp=t, scripts={"president": _president([{"instrument": active(t)[0], "coefficient": 1.5, "reason": "x"}])})
    add("malformed_president_not_an_object", targets_bp=t, scripts={"president": llmmod.Script("ok", "no")})
    add("malformed_president_one_bad_item_one_good", targets_bp=t, scripts={"president": _president([
        {"instrument": "PF_FAKEUSD", "coefficient": 0, "reason": "x"},
        {"instrument": active(t)[0], "coefficient": 0.5, "reason": "good"}])})  # fmt: skip
    # timeouts
    t = targets(3)
    add("timeout_one_member", targets_bp=t, scripts={"controller": llmmod.Script("timeout")})
    add("timeout_president_bar", targets_bp=t, scripts={"president": llmmod.Script("timeout")})
    add("timeout_president_veto_keeps_prior", kind="veto", targets_bp=t,
        prior={active(t)[0]: {"c": "0.5", "until_ts_offset": 3000, "why": "earlier"}},
        scripts={"president": llmmod.Script("timeout")})  # fmt: skip
    # a member down
    add("member_down_exception", targets_bp=t, scripts={"news_watcher": llmmod.Script("raise", message="connection reset")})
    add("member_down_error_result", targets_bp=t, scripts={"risk_advocate": llmmod.Script("error", message="max turns reached")})
    add("member_down_no_result", targets_bp=t, scripts={"controller": llmmod.Script("no_result")})
    add("all_members_down_president_still_brakes", targets_bp=t, scripts={
        "news_watcher": llmmod.Script("timeout"), "controller": llmmod.Script("raise", message="x"),
        "risk_advocate": llmmod.Script("no_result"), "president": _president(_items(rng, active(t)[:2]))})  # fmt: skip
    add("president_error_result", targets_bp=t, scripts={"president": llmmod.Script("error", message="overloaded")})
    # time and data
    add("spot_cycle_too_close", targets_bp=t, time_left_s=10.0, note="members would get 5 s: the council is not called")
    th = targets(4)
    add("held_contract_keeps_position", targets_bp=th, held={active(th)[0]: "data incomplete"}, exposure_bp={active(th)[0]: 900})
    tf = {i: 0 for i in INSTRUMENTS}
    tf[INSTRUMENTS[0]] = 1800
    add("flip_close_then_open", targets_bp=tf, exposure_bp={INSTRUMENTS[0]: -1500})
    # beyond arena's policy limits: the graph's risk node clamps, the hand-written council does not
    tb = {i: 0 for i in INSTRUMENTS}
    tb[INSTRUMENTS[1]] = 60000
    add("policy_breach_position_limit", targets_bp=tb, note="target above max_position_bp (50000): graph clamps, hand-written does not")
    return out


def to_inputs(spec: dict[str, Any], base: RoundInputs, round_id: int) -> tuple[RoundInputs, llmmod.FakeLLM]:
    from arena.perp.trend_council import Brake, snapshot_blocks

    engine = dataclasses.replace(base.engine, target_bp=dict(spec["targets_bp"]), held=dict(spec["held"]))
    now = base.now_ts
    prior = {
        i: Brake({"0": 0, "0.5": 1}[b["c"]], now + b["until_ts_offset"], b["why"]) for i, b in spec["prior"].items()
    }
    snap = {**base.snapshot, **snapshot_blocks(engine, prior, now)}
    inp = RoundInputs(
        round_id=round_id, kind=spec["kind"], now_ts=now, snapshot=snap, engine=engine, prior=prior,
        exposure_bp=dict(spec["exposure_bp"]), veto=spec["veto"], no_veto_reason=spec["no_veto_reason"],
        time_left_s=spec["time_left_s"], base_round=base.base_round, source=spec["id"],
    )  # fmt: skip
    scripts = {r: llmmod.Script(**s) for r, s in spec["scripts"].items()}
    return inp, llmmod.FakeLLM(scripts)


def base_inputs() -> RoundInputs:
    corpus.use_arena()
    evs = corpus.events()
    rec = next(r for r in corpus.rounds() if r.round_id == BASE_ROUND)
    return from_corpus(rec, evs)


if __name__ == "__main__":
    corpus.use_arena()
    specs = generate()
    (corpus.DATA / "scenarios.json").write_text(json.dumps({"seed": SEED, "scenarios": specs}, indent=1) + "\n")
    print(len(specs), "scenarios written")
