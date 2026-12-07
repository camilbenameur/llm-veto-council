"""The frozen corpus (data/): journaled rounds of one council portfolio, and what is rebuilt from them.

Read-only. The arena code is imported (never copied): from the installed package, or from a checkout; see `arena_path`.
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
PORTFOLIO = "council-perp:trend-1x"
MEMBER_KEYS = ("news_watcher", "controller", "risk_advocate", "president")


def arena_path() -> Path:
    """Where arena is (read-only use): $ARENA_PATH, else the installed package's folder, else ~/dev/arena."""
    if os.environ.get("ARENA_PATH"):
        return Path(os.environ["ARENA_PATH"])
    spec = importlib.util.find_spec("arena")
    if spec is not None and spec.origin:
        return Path(spec.origin).parent.parent
    return Path.home() / "dev" / "arena"


def use_arena() -> None:
    """Make `arena` importable, without writing bytecode under the checkout. An installed arena is used as it is,
    unless $ARENA_PATH names a checkout."""
    sys.dont_write_bytecode = True
    p = str(arena_path())
    if p not in sys.path and (os.environ.get("ARENA_PATH") or importlib.util.find_spec("arena") is None):
        sys.path.insert(0, p)


def _gz_text(path: Path) -> str:
    with gzip.open(path, "rb") as f:
        return f.read().decode("utf-8")


def manifest() -> dict[str, Any]:
    return json.loads((DATA / "MANIFEST.json").read_text())


def events() -> list[dict[str, Any]]:
    """The kept journal events of the portfolio, in journal order."""
    return [json.loads(line) for line in _gz_text(DATA / "events.jsonl.gz").splitlines() if line]


@dataclass(frozen=True)
class RoundRecord:
    round_id: int
    seq: int  # seq of the round_data event
    kind: str
    payload: dict[str, Any]  # the round_data payload
    decision: dict[str, Any] | None  # the agent_decision payload (None: the round has no decision)
    opinions: list[dict[str, Any]]  # the council_opinion payloads
    members: tuple[str, ...]  # the members with a recorded stream (empty: the council was not called)

    @property
    def trend(self) -> dict[str, Any] | None:
        return (self.decision or {}).get("trend")


def rounds() -> list[RoundRecord]:
    evs = events()
    by_round: dict[int, dict[str, Any]] = {}
    for e in evs:
        p = e["payload"]
        slot = by_round.setdefault(p.get("round", -1), {"opinions": []}) if "round" in p else None
        if slot is None:
            continue
        if e["type"] == "round_data":
            slot["rd"] = e
        elif e["type"] == "agent_decision":
            slot["dec"] = p
        elif e["type"] == "council_opinion":
            slot["opinions"].append(p)
    out = []
    man = {r["round"]: r for r in manifest()["rounds"]}
    for rid, slot in sorted(by_round.items()):
        if "rd" not in slot:
            continue
        rd = slot["rd"]
        out.append(
            RoundRecord(rid, rd["seq"], rd["payload"]["kind"], rd["payload"], slot.get("dec"),
                        slot["opinions"], tuple(man[rid]["members"]))
        )  # fmt: skip
    return out


def round_json(round_id: int) -> bytes:
    with gzip.open(DATA / "rounds" / str(round_id) / "round.json.gz", "rb") as f:
        return f.read()


def member_stream(round_id: int, member: str) -> list[str]:
    path = DATA / "rounds" / str(round_id) / "members" / f"{member}.stream.jsonl.gz"
    return _gz_text(path).splitlines()
