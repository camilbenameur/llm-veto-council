"""Non-regression of the bench: the hand-written implementation, fed the recorded replies, must find again
what the journal says it decided."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from . import corpus, handwritten

FIELDS = ("message_sha256", "coefficients", "final_bp", "actions", "parsed_except_justification", "justification_same_content", "justification_exact", "council_called", "council_off", "president_ok")


@dataclass
class RoundCheck:
    round_id: int
    kind: str
    has_decision: bool
    equal: dict[str, bool] = field(default_factory=dict)  # per field; empty when no journaled decision to compare

    @property
    def identical(self) -> bool:
        return self.has_decision and all(v for k, v in self.equal.items() if k != "justification_exact")

    @property
    def message_ok(self) -> bool:
        return self.equal.get("message_sha256", False)


def _no_just(parsed: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in parsed.items() if k != "justification"}


def _norm_just(text: str) -> str:
    """The justification lists the contracts in the engine's in-memory order, which the journal (sorted keys)
    does not keep: compare it with the contract list sorted."""
    head, _, rest = text.partition("targets ")
    targets, _, tail = rest.partition(". Council")
    return head + "targets " + ", ".join(sorted(targets.split(", "))) + ". Council" + tail


def check_round(rec: corpus.RoundRecord, evs: list[dict[str, Any]]) -> RoundCheck:
    rp = handwritten.replay_handwritten(rec, evs)
    msg_ok = rp.message_sha256 == rec.payload["message_sha256"]
    if rec.decision is None:
        return RoundCheck(rec.round_id, rec.kind, False, {"message_sha256": msg_ok})
    jt, jp = rec.decision["trend"], rec.decision["parsed"]
    rt = rp.trend
    eq = {
        "message_sha256": msg_ok,
        "coefficients": rt["coefficients"] == jt["coefficients"],
        "final_bp": rt["final_bp"] == jt["final_bp"],
        "actions": rp.parsed["actions"] == jp["actions"],
        "parsed_except_justification": _no_just(rp.parsed) == _no_just(jp),
        "justification_same_content": _norm_just(rp.parsed["justification"]) == _norm_just(jp["justification"]),
        "justification_exact": rp.parsed["justification"] == jp["justification"],
        "council_called": rt["council_called"] == jt["council_called"],
        "council_off": rt["council_off"] == jt["council_off"],
        "president_ok": rt["president_ok"] == jt["president_ok"],
    }
    return RoundCheck(rec.round_id, rec.kind, True, eq)


def run_all() -> list[RoundCheck]:
    corpus.use_arena()
    evs = corpus.events()
    return [check_round(r, evs) for r in corpus.rounds()]


def summary(checks: list[RoundCheck]) -> dict[str, Any]:
    decided = [c for c in checks if c.has_decision]
    return {
        "rounds": len(checks),
        "rounds_with_journaled_decision": len(decided),
        "rounds_without_decision": [c.round_id for c in checks if not c.has_decision],
        "identical_on_all_fields_but_justification_order": sum(c.identical for c in decided),
        "message_sha256_identical": sum(c.message_ok for c in checks),
        "per_field": {f: sum(c.equal.get(f, False) for c in decided) for f in FIELDS if f != "message_sha256"},
        "not_identical": [c.round_id for c in decided if not c.identical],
    }


if __name__ == "__main__":
    print(json.dumps(summary(run_all()), indent=1))
