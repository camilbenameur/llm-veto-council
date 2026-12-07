"""Kill, resume, approval: each step is a separate OS process, the only thing they share is the SQLite file."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

NFP = "1796387400"
ROOT = Path(__file__).resolve().parents[1]


def demo(tmp, name, *args, db="c.sqlite"):
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}:{os.environ.get('ARENA_PATH', str(Path.home() / 'dev' / 'arena'))}",
           "PYTHONDONTWRITEBYTECODE": "1"}  # fmt: skip
    calls = tmp / f"{name}.calls"
    p = subprocess.run(
        [sys.executable, "-m", "council_graph_bench.resume_demo", "--db", str(tmp / db), "--calls", str(calls), "--round", NFP, *args],
        capture_output=True, text=True, env=env, cwd=ROOT,
    )  # fmt: skip
    seen = calls.read_text().split() if calls.exists() else []
    return p.returncode, (json.loads(p.stdout) if p.stdout.strip() else None), seen


def test_a_killed_process_resumes_without_calling_the_members_again(tmp_path):
    rc, out, seen = demo(tmp_path, "run1", "--crash-at", "president")
    assert rc == -9 and out is None  # SIGKILL
    assert sorted(seen) == ["controller", "news_watcher", "risk_advocate"]  # the three members had answered
    rc, out, seen2 = demo(tmp_path, "run2")
    assert rc == 0 and seen2 == ["president"]  # only the President is called after the resume
    rc, ref, seen3 = demo(tmp_path, "ref", db="fresh.sqlite")  # an uninterrupted run
    assert len(seen3) == 4
    assert (out["coefficients"], out["final_bp"], out["actions"]) == (ref["coefficients"], ref["final_bp"], ref["actions"])
    assert out["audit_ok"]


def test_a_round_above_the_threshold_waits_for_a_human_and_resumes_in_another_process(tmp_path):
    rc, out, seen = demo(tmp_path, "w1", "--threshold", "1000")
    assert rc == 0 and out["waiting_for_approval"] and len(seen) == 4
    assert out["interrupt"][0]["increase_bp"] > 1000
    rc, out, seen2 = demo(tmp_path, "w2", "--threshold", "1000", "--answer", "approve:second.pair.of.eyes")
    assert not out["waiting_for_approval"] and seen2 == []  # no model call at all after the approval
    assert len(out["actions"]) == 3 and all(a["action"].startswith("open") for a in out["actions"])
    assert out["audit_ok"] and "approval" in out["audit_nodes"]


def test_a_refusal_or_an_unnamed_approver_means_reduce_only(tmp_path):
    for k, answer in enumerate(("reject:alice", "approve:")):
        db = f"r{k}.sqlite"
        demo(tmp_path, f"a{k}", "--threshold", "1000", db=db)
        _, out, seen = demo(tmp_path, f"b{k}", "--threshold", "1000", "--answer", answer, db=db)
        assert out["actions"] == [] and seen == []  # the account is flat: nothing may be added


def test_below_the_threshold_nothing_is_asked(tmp_path):
    _, out, _ = demo(tmp_path, "low", "--threshold", "100000")
    assert not out["waiting_for_approval"] and len(out["actions"]) == 3
