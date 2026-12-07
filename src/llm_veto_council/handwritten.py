"""Replay of the hand-written implementation (arena's TrendDecider, imported unchanged) on a frozen round."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import corpus
from .recorded import RecordedRunner

NOW = "now_ts"


@dataclass
class Replay:
    round_id: int
    message_sha256: str
    trend: dict[str, Any]  # the `extra["trend"]` dict
    parsed: Any  # parse_decision output (the journaled `parsed`)
    calls: list[str]


def rebuild_inputs(rec: corpus.RoundRecord, evs: list[dict[str, Any]], data: dict[str, Any]):
    """The engine target, the coefficients in force and the snapshot of one round, from the journal events
    that came BEFORE its round_data (later ones would change brakes_in_force and council_record)."""
    from arena.perp import trend_council as tc
    from arena.perp.agent_round import snapshot
    from arena.perp.council import council_record

    p = rec.payload
    prior_ev = [e for e in evs if e["seq"] < rec.seq]
    now_ts = data["meta"]["now_ts"]
    end_ts = tc.bar_close(now_ts)
    engine = tc.latest_engine(prior_ev, corpus.PORTFOLIO, end_ts)
    prior = tc.brakes_in_force(prior_ev, corpus.PORTFOLIO, end_ts)
    snap = {
        **snapshot(data, p["kind"], json.loads(p["trigger"])),
        **tc.snapshot_blocks(engine, prior, now_ts),
        "council_summary": council_record(prior_ev, corpus.PORTFOLIO, now_ts),
    }
    return engine, prior, snap, now_ts


def council_config():
    """arena's `load_council` on the frozen config. The copy in data/ names the models generically
    (`member-model`, `president-model`); arena's loader only accepts its own model names, so they are filled in
    from arena's constants in a temporary copy. The model names reach neither the messages nor the decisions:
    both implementations talk to an `LLM`, which chooses the model itself."""
    import shutil
    import tempfile

    from arena.perp.council import MEMBERS_MODEL, PRESIDENT_MODELS, load_council

    # the trend council's president is the one allowed president model that is not the members' model
    president = next(name for name in PRESIDENT_MODELS if name != MEMBERS_MODEL)
    src = corpus.DATA / "config"
    with tempfile.TemporaryDirectory(prefix="council-config-") as tmp:
        for f in src.glob("*.toml"):
            shutil.copy(f, Path(tmp) / f.name)
        main = Path(tmp) / "perp-council-trend-1x.toml"
        text = main.read_text().replace('"member-model"', f'"{MEMBERS_MODEL}"').replace('"president-model"', f'"{president}"')
        main.write_text(text)
        return load_council(main)


def replay_handwritten(rec: corpus.RoundRecord, evs: list[dict[str, Any]], workroot: Path | None = None) -> Replay:
    """Run TrendDecider.decide on the recorded streams. The exposure (read from the account at planning time
    in production) is the journaled one, `trend.exposure_bp`: an input, not a result under test."""
    import hashlib

    from arena.perp import trend_council as tc
    from arena.perp.agent import parse_decision

    data = json.loads(corpus.round_json(rec.round_id))
    engine, prior, snap, now_ts = rebuild_inputs(rec, evs, data)
    exposure = dict((rec.trend or {}).get("exposure_bp", {}))
    cfg = council_config()
    runner = RecordedRunner(rec.round_id)
    veto = rec.kind != "restoration"
    no_veto_reason = "restoration" if rec.kind == "restoration" else None
    with tempfile.TemporaryDirectory(dir=workroot, prefix=f"round-{rec.round_id}-") as tmp:
        round_dir = Path(tmp) / "round"
        round_dir.mkdir()
        (round_dir / "round.json").write_bytes(corpus.round_json(rec.round_id))
        decider = tc.TrendDecider(
            cfg, Path(tmp) / "work", engine, now_ts, lambda: exposure, kind=rec.kind, prior=prior,
            veto=veto, no_veto_reason=no_veto_reason, runner=runner,
        )  # fmt: skip
        sha = hashlib.sha256(decider.message(snap).encode()).hexdigest()
        res = decider.decide(round_dir, snap)
    parsed, _err, _intents = parse_decision(
        res.decision, cfg.portfolio, rec.round_id, now_ts,
        max_size_pct=decider.max_size_pct, max_actions=decider.max_actions,
    )  # fmt: skip
    return Replay(rec.round_id, sha, res.extra["trend"], json.loads(json.dumps(parsed, default=str)), runner.calls)
