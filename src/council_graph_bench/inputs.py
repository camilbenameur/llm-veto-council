"""The inputs of one council round, from the frozen corpus or from a synthetic scenario, in one shape that both
implementations (hand-written and graph) are fed with."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import corpus, handwritten


@dataclass
class RoundInputs:
    round_id: int
    kind: str  # bar | veto | restoration
    now_ts: int
    snapshot: dict[str, Any]
    engine: Any  # arena EngineTarget
    prior: dict[str, Any]  # contract -> arena Brake, the coefficients in force before the round
    exposure_bp: dict[str, int]
    veto: bool = True
    no_veto_reason: str | None = None
    time_left_s: float | None = None  # time before the spot cycle (None: unbounded)
    base_round: int = 0  # the corpus round whose round.json the members' tools would read
    source: str = "corpus"
    expect: dict[str, Any] = field(default_factory=dict)  # what the journal says (corpus rounds only)


def from_corpus(rec: corpus.RoundRecord, evs: list[dict[str, Any]]) -> RoundInputs:
    import json

    data = json.loads(corpus.round_json(rec.round_id))
    engine, prior, snap, now_ts = handwritten.rebuild_inputs(rec, evs, data)
    return RoundInputs(
        round_id=rec.round_id, kind=rec.kind, now_ts=now_ts, snapshot=snap, engine=engine, prior=prior,
        exposure_bp=dict((rec.trend or {}).get("exposure_bp", {})),
        veto=rec.kind != "restoration", no_veto_reason="restoration" if rec.kind == "restoration" else None,
        base_round=rec.round_id, source="corpus",
        expect={"message_sha256": rec.payload["message_sha256"], "trend": rec.trend},
    )  # fmt: skip
