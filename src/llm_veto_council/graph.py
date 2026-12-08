"""The Trend Council as a LangGraph state graph.

Only the orchestration is new. Every pure function comes from arena's `trend_council` unchanged
(`parse_proposals`, `parse_president`, `merge_brakes`, `final_targets`, `plan_actions`, `snapshot_blocks`,
the prompts and schemas, `parse_decision`).

    START -> gate -> member x3 (Send, parallel) -> president -> resolve -> risk -> approval -> plan -> audit -> END
                 \\------------------------------------------> resolve        (council not called)

What the graph adds to the hand-written `TrendDecider`, none of it a better prediction:
- `risk`: a deterministic compliance node (arena's policy limits, the "brakes never raise" invariant);
- `approval`: a human approval (`interrupt`) when the round would add more exposure than a configured threshold;
- a SQLite checkpoint after every step, `thread_id` = the round id: a killed process resumes without calling again
  a model that already answered;
- `audit`: a hash-chained trail of what every step saw and decided.
"""

from __future__ import annotations

import hashlib
import json
import operator
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt

from . import llm as llmmod
from .inputs import RoundInputs

STAGES = {"gate": 0, "member": 1, "president": 2, "resolve": 3, "risk": 4, "approval": 5, "plan": 6}
GENESIS = "0" * 64


class StaleInputs(RuntimeError):
    """The inputs given at resume are not the ones the checkpointed round started with."""


class State(TypedDict, total=False):
    inp: dict[str, Any]
    called: bool
    off: str | None
    members: Annotated[list[dict[str, Any]], operator.add]
    facts: Annotated[list[dict[str, Any]], operator.add]
    president: dict[str, Any] | None
    pres_error: str | None
    pres_record: dict[str, Any] | None
    brakes: dict[str, Any]
    risk: dict[str, Any]
    approval: dict[str, Any] | None
    result: dict[str, Any]
    audit: list[dict[str, Any]]


@dataclass
class Ctx:
    """What is passed next to the state, never checkpointed: the (large, static) snapshot and the doubles."""

    snapshot: dict[str, Any]


def jsonable(x: Any) -> Any:
    return json.loads(json.dumps(x, default=lambda o: str(o) if isinstance(o, Decimal) else o.__dict__))


def fact(node: str, order: int, data: dict[str, Any]) -> dict[str, Any]:
    return {"facts": [{"stage": STAGES[node], "order": order, "node": node, "data": jsonable(data)}]}


def serialize_inputs(i: RoundInputs, portfolio: str) -> dict[str, Any]:
    from arena.perp.trend_council import brakes_payload

    return {
        "round_id": i.round_id, "kind": i.kind, "now_ts": i.now_ts, "veto": i.veto, "no_veto_reason": i.no_veto_reason,
        "time_left_s": i.time_left_s, "engine": i.engine.payload(portfolio), "prior": brakes_payload(i.prior),
        "exposure_bp": dict(i.exposure_bp), "snapshot_sha256": llmmod.digest(i.snapshot),
    }  # fmt: skip


def chain(round_id: int, facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The audit trail: the facts in a canonical order (stage, member order), each hashed with its predecessor."""
    out, prev = [], GENESIS
    for seq, f in enumerate(sorted(facts, key=lambda f: (f["stage"], f["order"]))):
        body = {"round": round_id, "seq": seq, "node": f["node"], "data": f["data"], "prev": prev}
        prev = llmmod.digest(body)
        out.append({**body, "hash": prev})
    return out


def verify_chain(entries: list[dict[str, Any]]) -> bool:
    prev = GENESIS
    for e in entries:
        body = {k: e[k] for k in ("round", "seq", "node", "data", "prev")}
        if e["prev"] != prev or llmmod.digest(body) != e["hash"]:
            return False
        prev = e["hash"]
    return True


def build_graph(cfg: Any, llm: llmmod.LLM, *, checkpointer: Any = None, approval_threshold_bp: int | None = None,
                max_budget_usd: str = "1.00", audit_dir: Path | None = None):  # fmt: skip
    from arena.perp.agent import parse_decision
    from arena.perp.ledger import BP
    from arena.perp.trend_council import (
        BAR_S, DECISION_SCHEMA, ENGINE_VERSION, HALVES, MAX_ACTIONS, MIN_CALL_S, PRESIDENT, PROPOSAL_SCHEMA,
        STAGE_A, EngineTarget, TrendDecider, VetoMemberDecider, brakes_from_payload, brakes_payload, final_targets,
        member_sha256, merge_brakes, parse_president, parse_proposals, plan_actions, prompts_sha256,
        member_prompt,
    )  # fmt: skip

    portfolio, policy = cfg.portfolio, cfg.policy
    budget_uusd = int(Decimal(max_budget_usd) * 1_000_000)

    def timeout_s(inp: dict[str, Any], president: bool) -> float:
        base = float(cfg.president_timeout_s if president else cfg.member_timeout_s)
        left = inp["time_left_s"]
        return base if left is None else max(0.0, min(base, left if president else left / 2))

    def ceiling(president: bool) -> int:
        return max(1, budget_uusd // 2) if president else max(1, budget_uusd // 8)

    def call(member: Any, opinions: list[dict[str, Any]] | None, ctx: Ctx, inp: dict[str, Any]):
        president = member.stage == "C"
        dec = VetoMemberDecider(
            cfg.president_model if president else cfg.model, portfolio, Path("."), None,
            max_tool_calls=cfg.member_max_tool_calls, member=member, opinions=opinions,
            schema=DECISION_SCHEMA if president else PROPOSAL_SCHEMA,
        )  # fmt: skip
        user = dec.message(ctx.snapshot)
        t = timeout_s(inp, president)
        try:
            r = llm.invoke(member.key, dec.system_prompt(), user, dec.output_schema(), t)
        except Exception as exc:  # noqa: BLE001 (one member's failure never stops the round)
            r = llmmod.LLMReply(error=f"member crashed: {type(exc).__name__}: {str(exc)[:200]}")
        cost = max(r.cost_uusd, ceiling(president)) if r.timed_out else r.cost_uusd
        return r, cost, hashlib.sha256(user.encode()).hexdigest()

    # ------------------------------------------------------------------------------------ nodes

    def gate(state: State, config) -> dict[str, Any]:
        inp, ctx = state["inp"], config["configurable"]["ctx"]
        if llmmod.digest(ctx.snapshot) != inp["snapshot_sha256"]:
            raise StaleInputs("the snapshot given at resume is not the one the round started with")
        eng = EngineTarget.from_payload(inp["engine"])
        off = inp["no_veto_reason"]
        called = False
        if inp["veto"] and not (any(eng.target_bp.values()) or any(inp["exposure_bp"].values())):
            off = "nothing_to_brake"
        elif inp["veto"] and timeout_s(inp, False) < MIN_CALL_S:
            off = "spot_cycle"
        elif inp["veto"]:
            called = True
        data = {"called": called, "off": off, "kind": inp["kind"], "snapshot_sha256": inp["snapshot_sha256"],
                "engine_version": ENGINE_VERSION, "prompts_sha256": prompts_sha256() if called else None}  # fmt: skip
        return {"called": called, "off": off, "members": [], **fact("gate", 0, data)}

    def route(state: State):
        return [Send("member", {"role": m.key}) for m in STAGE_A] if state["called"] else "resolve"

    def member(arg: dict[str, Any], config) -> dict[str, Any]:
        ctx = config["configurable"]["ctx"]
        inp = config["configurable"]["inp"]
        m = next(m for m in STAGE_A if m.key == arg["role"])
        r, cost, user_sha = call(m, None, ctx, inp)
        opinion, error = (None, r.error)
        if r.structured is not None:
            opinion, error = parse_proposals(r.structured)
        rec = {
            "member": m.key, "name": m.name, "stage": m.stage, "persona_sha256": member_sha256(m), "opinion": opinion,
            "error": None if opinion is not None else (error or "no opinion")[:300], "cost_uusd": cost,
            "input_tokens": r.input_tokens, "output_tokens": r.output_tokens, "latency_ms": r.latency_ms,
            "tool_calls": r.tool_calls, "model_returned": r.model, "stream_sha256": r.stream_sha256,
        }  # fmt: skip
        audit = {**rec, "message_sha256": user_sha, "reply_sha256": llmmod.digest(r.structured)}
        return {"members": [rec], **fact("member", STAGE_A.index(m), audit)}

    def president(state: State, config) -> dict[str, Any]:
        ctx, inp = config["configurable"]["ctx"], state["inp"]
        recs = sorted(state["members"], key=lambda r: [m.key for m in STAGE_A].index(r["member"]))
        seen = [{"member": r["name"], "role": r["member"], **r["opinion"]} for r in recs if r["opinion"] is not None]
        if timeout_s(inp, True) < MIN_CALL_S:
            err = "president: not called, the spot cycle is too close"
            return {"president": None, "pres_error": err, "pres_record": None, **fact("president", 0, {"error": err})}
        r, cost, user_sha = call(PRESIDENT, seen, ctx, inp)
        decision, error = None, None
        if r.structured is None:
            error = f"president: {r.error or 'no decision'}"[:300]
        else:
            decision, error = parse_president(r.structured)
        halves = {i: list(v) for i, v in decision["halves"].items()} if decision else None
        pres = {**decision, "halves": halves} if decision else None
        rec = {"cost_uusd": cost, "latency_ms": r.latency_ms, "tool_calls": r.tool_calls, "model_returned": r.model}
        audit = {**rec, "message_sha256": user_sha, "reply_sha256": llmmod.digest(r.structured), "error": error,
                 "persona_sha256": member_sha256(PRESIDENT), "decision": pres}  # fmt: skip
        return {"president": pres, "pres_error": error, "pres_record": rec, **fact("president", 0, audit)}

    def resolve(state: State) -> dict[str, Any]:
        inp, pres = state["inp"], state.get("president")
        eng = EngineTarget.from_payload(inp["engine"])
        valid = {i: b for i, b in brakes_from_payload(inp["prior"]).items() if b.until_ts > inp["now_ts"]}
        if inp["kind"] == "restoration":
            brakes = dict(valid)
        elif pres is not None:
            until = min(eng.end_ts + BAR_S, inp["now_ts"] + pres["validity_h"] * 3600)
            halves = {i: (h, why) for i, (h, why) in pres["halves"].items()}
            brakes = merge_brakes(halves, until, valid, only_lower=inp["kind"] == "veto")
        else:  # no council, or its President failed: the brakes in force stay (veto) or are lifted (bar)
            brakes = dict(valid) if inp["kind"] == "veto" else {}
        payload = brakes_payload(brakes)
        return {"brakes": payload, **fact("resolve", 0, {"prior": inp["prior"], "brakes": payload, "president_ok": pres is not None})}

    def risk(state: State) -> dict[str, Any]:
        """Deterministic compliance: no model, no randomness. Arena's policy limits, the invariants of a veto."""
        inp = state["inp"]
        eng = EngineTarget.from_payload(inp["engine"])
        final = final_targets(eng.target_bp, brakes_from_payload(state["brakes"]))
        violations: list[dict[str, Any]] = []
        for i, t in eng.target_bp.items():  # a brake only lowers: same sign, never farther from zero
            f = final[i]
            if abs(f) > abs(t) or (f != 0 and (f > 0) != (t > 0)):
                violations.append({"check": "brake_never_raises", "contract": i, "engine": t, "final": f})
                final[i] = 0
        for i, f in final.items():  # arena's per-contract position limit
            if abs(f) > policy.max_position_bp:
                violations.append({"check": "max_position_bp", "contract": i, "final": f, "limit": policy.max_position_bp})
                final[i] = policy.max_position_bp if f > 0 else -policy.max_position_bp
        gross = sum(abs(f) for f in final.values())
        if gross > policy.max_leverage_bp:  # arena's gross-exposure limit: scale every contract down
            violations.append({"check": "max_leverage_bp", "gross": gross, "limit": policy.max_leverage_bp})
            # truncate toward zero: floor division would round a short away from zero and could leave gross above the limit
            final = {i: (abs(f) * policy.max_leverage_bp // gross) * (1 if f >= 0 else -1) for i, f in final.items()}
        cur, band = inp["exposure_bp"], cfg.trend.rebalance_band_bp
        increase = 0  # exposure the round would ADD (what a human is asked to approve)
        for i, f in final.items():
            c = cur.get(i, 0)
            if i in eng.held or abs(f - c) <= band:
                continue
            increase += abs(f) if c != 0 and (c > 0) != (f > 0) or c == 0 else max(0, abs(f) - abs(c))
        needs = approval_threshold_bp is not None and increase > approval_threshold_bp
        out = {"final_bp": final, "violations": violations, "increase_bp": increase, "needs_approval": needs,
               "threshold_bp": approval_threshold_bp}  # fmt: skip
        return {"risk": out, **fact("risk", 0, out)}

    def approval(state: State) -> dict[str, Any]:
        r, inp = state["risk"], state["inp"]
        if not r["needs_approval"]:
            return {"approval": None, **fact("approval", 0, {"required": False})}
        answer = interrupt({"round": inp["round_id"], "increase_bp": r["increase_bp"], "threshold_bp": r["threshold_bp"],
                            "final_bp": r["final_bp"], "brakes": state["brakes"]})  # fmt: skip
        who = answer.get("approver") if isinstance(answer, dict) else None
        name = who.strip()[:80] if isinstance(who, str) else ""  # a None or a number is not a name (str(None) is "None")
        ok = isinstance(answer, dict) and answer.get("approved") is True and bool(name)
        rec = {"required": True, "approved": ok, "approver": name}
        return {"approval": rec, **fact("approval", 0, rec)}

    def plan(state: State) -> dict[str, Any]:
        inp, risk_out, appr = state["inp"], state["risk"], state.get("approval")
        eng = EngineTarget.from_payload(inp["engine"])
        brakes = brakes_from_payload(state["brakes"])
        final = dict(risk_out["final_bp"])
        cur = inp["exposure_bp"]
        if appr is not None and not appr["approved"]:  # refused (or unreadable answer): reduce-only
            for i, f in final.items():
                c = cur.get(i, 0)
                final[i] = f if c != 0 and (c > 0) == (f > 0) and abs(f) <= abs(c) else (0 if c == 0 or (c > 0) != (f > 0) else c)
        actions = plan_actions(final, cur, eng.held, cfg.trend)
        decider = TrendDecider(cfg, Path("."), eng, inp["now_ts"], lambda: cur, kind=inp["kind"], prior={})
        pres_ok = state.get("president") is not None
        decision = {"actions": actions, "justification": decider._justification(final, brakes, actions, decided=pres_ok)}
        _parsed, err, _ = parse_decision(
            decision, portfolio, inp["round_id"], inp["now_ts"], max_size_pct=max(100, policy.max_order_bp * 100 // BP),
            max_actions=MAX_ACTIONS,
        )  # fmt: skip
        blocked = err is not None  # an order list arena's own parser refuses is never emitted
        if blocked:
            decision["actions"] = actions = []
        pres = state.get("president")
        trend = {
            "kind": inp["kind"], "bar_ts": eng.bar_ts, "bar_end_ts": eng.end_ts, "targets_bp": dict(eng.target_bp),
            "final_bp": final, "held": dict(eng.held), "exposure_bp": dict(cur), "coefficients": state["brakes"],
            "council_called": state["called"], "council_off": state["off"], "president_ok": pres_ok,
            "president_error": state.get("pres_error"), "validity_h": pres["validity_h"] if pres else None,
            "justification": pres["justification"] if pres else None,
        }  # fmt: skip
        members = sorted(state["members"], key=lambda r: [m.key for m in STAGE_A].index(r["member"]))
        cost = sum(r["cost_uusd"] for r in members) + (state.get("pres_record") or {}).get("cost_uusd", 0)
        res = {"decision": jsonable(decision), "trend": jsonable(trend), "members": members, "cost_uusd": cost,
               "blocked_by_order_parser": err if blocked else None, "action_errors": len(_parsed["action_errors"]) if _parsed else 0}  # fmt: skip
        return {"result": res, **fact("plan", 0, {"actions": jsonable(actions), "final_bp": final, "blocked": err})}

    def audit(state: State) -> dict[str, Any]:
        trail = chain(state["inp"]["round_id"], state["facts"])
        if audit_dir is not None:
            audit_dir.mkdir(parents=True, exist_ok=True)
            (audit_dir / f"{state['inp']['round_id']}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in trail))
        return {"audit": trail}

    g = StateGraph(State)
    for name, fn in (("gate", gate), ("member", member), ("president", president), ("resolve", resolve),
                     ("risk", risk), ("approval", approval), ("plan", plan), ("audit", audit)):  # fmt: skip
        g.add_node(name, fn)
    g.add_edge(START, "gate")
    g.add_conditional_edges("gate", route, ["member", "resolve"])
    g.add_edge("member", "president")
    for a, b in (("president", "resolve"), ("resolve", "risk"), ("risk", "approval"), ("approval", "plan"),
                 ("plan", "audit"), ("audit", END)):  # fmt: skip
        g.add_edge(a, b)
    return g.compile(checkpointer=checkpointer)


class Council:
    """The compiled graph with the round-level API: `run` (or resume), `answer` an approval, read the state."""

    def __init__(self, cfg: Any, llm: llmmod.LLM, *, checkpointer: Any = None, **kw: Any) -> None:
        self.cfg, self.graph = cfg, build_graph(cfg, llm, checkpointer=checkpointer, **kw)
        # "sync": the checkpoint is on disk before the next step starts. The default ("async") lost the
        # checkpoint of a SIGKILLed process in the kill/resume test: the members were called again.
        self._dur = {"durability": "sync"} if checkpointer is not None else {}

    def _config(self, i: RoundInputs) -> dict[str, Any]:
        inp = serialize_inputs(i, self.cfg.portfolio)
        return {"configurable": {"thread_id": str(i.round_id), "ctx": Ctx(i.snapshot), "inp": inp}}, inp

    def _refuse_other_inputs(self, config: dict[str, Any], inp: dict[str, Any]) -> bool:
        """True when the thread has a checkpoint. Raises StaleInputs when it was started on other inputs: the check
        in the gate node alone runs only on a fresh start, not on a resume after it (a round parked at the approval,
        or killed before the President, would otherwise go on with a snapshot it did not start with)."""
        if self.graph.checkpointer is None:
            return False
        snap = self.graph.get_state(config)
        if snap.created_at is None:
            return False
        was = (snap.values.get("inp") or {}).get("snapshot_sha256")
        if was is not None and was != inp["snapshot_sha256"]:
            raise StaleInputs("the snapshot given at resume is not the one the round started with")
        return True

    def run(self, i: RoundInputs) -> dict[str, Any]:
        """Start the round, or continue it from its checkpoint when the thread already has one."""
        config, inp = self._config(i)
        started = self._refuse_other_inputs(config, inp)
        return self.graph.invoke(None if started else {"inp": inp}, config, **self._dur)

    def answer(self, i: RoundInputs, approved: bool, approver: str) -> dict[str, Any]:
        config, inp = self._config(i)
        self._refuse_other_inputs(config, inp)
        return self.graph.invoke(Command(resume={"approved": approved, "approver": approver}), config, **self._dur)

    def pending(self, i: RoundInputs) -> list[Any]:
        config, _ = self._config(i)
        return [t.interrupts for t in self.graph.get_state(config).tasks if t.interrupts]
