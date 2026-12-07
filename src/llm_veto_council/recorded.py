"""A Runner (the CLI runner seam of arena's AgentDecider) that replays recorded streams: no model, no cost."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

from .corpus import MEMBER_KEYS, member_stream

ROLE_MARK = "## Your role: "


ROLES = {
    "the News Watcher": "news_watcher",
    "the Data Controller": "controller",
    "the Risk Advocate": "risk_advocate",
    "the President": "president",
}


def role_of(cmd: list[str]) -> str:
    """The member key named in the system prompt of the command (the same trick as arena's own test stub)."""
    system = cmd[cmd.index("--system-prompt") + 1]
    for name, key in ROLES.items():
        if f"{ROLE_MARK}{name}\n" in system:
            return key
    raise LookupError("no known role in the system prompt")


class RecordedRunner:
    """Returns the recorded stream of the role for one round. Thread-safe; keeps the order of the calls."""

    def __init__(self, round_id: int) -> None:
        self.round_id = round_id
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def __call__(
        self, cmd: list[str], stdin: str, env: dict[str, str], cwd: Path, timeout: float
    ) -> tuple[int, list[str], str]:
        role = role_of(cmd)
        assert role in MEMBER_KEYS
        with self._lock:
            self.calls.append(role)
        return 0, member_stream(self.round_id, role), ""


RunnerFactory = Callable[[int], RecordedRunner]
