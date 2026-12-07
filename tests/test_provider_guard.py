"""The paid path is guarded; nothing here reaches a network."""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path

import pytest

from council_graph_bench import llm as llmmod

ROOT = Path(__file__).resolve().parents[1]


def test_the_spending_cap_is_checked_before_the_call():
    p = object.__new__(llmmod.OpenAICompatLLM)  # no client: any attempt to call would raise AttributeError
    p.models, p.max_usd, p.max_tokens, p.spent_usd, p._lock = {"member": "member-model", "president": "x"}, 0.0001, 1200, 0.0, threading.Lock()
    with pytest.raises(llmmod.BudgetExceeded):
        p.invoke("controller", "s" * 30000, "u", {}, 10.0)
    assert p.spent_usd == 0.0


def test_the_paid_script_refuses_without_the_flag_and_a_key():
    r = subprocess.run([sys.executable, "scripts/paid_replay.py", "--max-usd", "1"], cwd=ROOT, capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(Path.home() / "dev" / "arena")})  # fmt: skip
    assert r.returncode != 0 and "refused" in r.stderr
