"""One normalised outcome per (implementation, round), and the two ways of producing it."""

from __future__ import annotations

import json
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from . import corpus, handwritten, llm as llmmod
from .inputs import RoundInputs

# the fields that must be equal for two implementations to "agree" on a round
DECISION_FIELDS = ("coefficients", "final_bp", "actions", "action_errors")
BEHAVIOUR_FIELDS = ("council_called", "council_off", "president_ok", "president_error", "members", "validity_h")
TEXT_FIELDS = ("justification", "cost_uusd", "calls")


@dataclass
class Outcome:
    coefficients: dict[str, Any]
    final_bp: dict[str, int]
    actions: list[dict[str, Any]]
    action_errors: int
    council_called: bool
    council_off: str | None
    president_ok: bool
    president_error: str | None
    members: list[list[Any]]  # [member, error|None] in council order
    validity_h: int | None
    justification: str
    cost_uusd: int
    calls: list[str]
    seconds: float = 0.0  # wall time of the run (not part of the comparison)
    raw: Any = None  # the implementation's own result object (hand-written: AgentResult)

    def diff(self, other: Outcome, fields: tuple[str, ...] = DECISION_FIELDS + BEHAVIOUR_FIELDS + TEXT_FIELDS) -> list[str]:
        return [f for f in fields if getattr(self, f) != getattr(other, f)]


def _parsed(decision: dict[str, Any], cfg: Any, i: RoundInputs) -> tuple[list[dict[str, Any]], int]:
    from decimal import Decimal

    from arena.perp.agent import parse_decision
    from arena.perp.ledger import BP
    from arena.perp.trend_council import MAX_ACTIONS

    # the graph's state is JSON: decimals travel as text and are given back their type before parsing
    decision = {**decision, "actions": [
        {k: Decimal(v) if k in ("size_pct", "stop_pct", "expected_move_pct") and isinstance(v, str) else v
         for k, v in a.items()} for a in decision["actions"]]}  # fmt: skip
    parsed, err, _ = parse_decision(
        decision, cfg.portfolio, i.round_id, i.now_ts, max_size_pct=max(100, cfg.policy.max_order_bp * 100 // BP),
        max_actions=MAX_ACTIONS,
    )  # fmt: skip
    if parsed is None:
        return [], -1
    return json.loads(json.dumps(parsed["actions"], default=str)), len(parsed["action_errors"])


def run_handwritten(i: RoundInputs, llm: llmmod.LLM, cfg: Any, workroot: Path | None = None) -> Outcome:
    """arena's TrendDecider.decide, unchanged, talking to `llm` through arena's Runner seam."""
    import time as _t

    from arena.perp import trend_council as tc

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=workroot, prefix=f"round-{i.round_id}-") as tmp:
        round_dir = Path(tmp) / "round"
        round_dir.mkdir()
        (round_dir / "round.json").write_bytes(corpus.round_json(i.base_round))
        decider = tc.TrendDecider(
            cfg, Path(tmp) / "work", i.engine, i.now_ts, lambda: dict(i.exposure_bp), kind=i.kind, prior=i.prior,
            veto=i.veto, no_veto_reason=i.no_veto_reason, runner=llmmod.LLMRunner(llm),
            deadline=None if i.time_left_s is None else _t.monotonic() + i.time_left_s,
        )  # fmt: skip
        res = decider.decide(round_dir, i.snapshot)
    seconds = time.perf_counter() - t0
    t = res.extra["trend"]
    actions, n_err = _parsed(res.decision, cfg, i)
    members = [[r["member"], r["error"]] for r in res.council]
    return Outcome(
        t["coefficients"], t["final_bp"], actions, n_err, t["council_called"], t["council_off"], t["president_ok"],
        t["president_error"], members, t["validity_h"], res.decision["justification"], res.cost_uusd,
        sorted(getattr(llm, "calls", [])), seconds, res,
    )  # fmt: skip


def run_graph(council: Any, i: RoundInputs, llm: llmmod.LLM) -> tuple[Outcome, dict[str, Any]]:
    """The LangGraph council on the same inputs. Returns the outcome and the whole final state."""
    t0 = time.perf_counter()
    state = council.run(i)
    seconds = time.perf_counter() - t0
    res, t = state["result"], state["result"]["trend"]
    actions, n_err = _parsed(res["decision"], council.cfg, i)
    members = [[r["member"], r["error"]] for r in res["members"]]
    return Outcome(
        t["coefficients"], t["final_bp"], actions, n_err, t["council_called"], t["council_off"], t["president_ok"],
        t["president_error"], members, t["validity_h"], res["decision"]["justification"], res["cost_uusd"],
        sorted(getattr(llm, "calls", [])), seconds,
    ), state  # fmt: skip
