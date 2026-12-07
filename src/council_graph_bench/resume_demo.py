"""One process of the kill / resume / approval experiments (run as a subprocess by the tests and the bench).

    python -m council_graph_bench.resume_demo --db X.sqlite --calls calls.log --round 1796387400 \
        [--crash-at president [--crash-delay 1.0]] [--threshold 500] [--answer approve:alice | reject:bob]

Every model call appends its role to --calls BEFORE it is made, so the file survives a SIGKILL.
Prints one JSON line: whether the round is waiting for an approval, and its outcome when it ended.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time

from . import corpus, handwritten, inputs, llm as llmmod


class CrashAt:
    """Kills its own process (SIGKILL: no cleanup, no flush) when `role` is called."""

    def __init__(self, inner: llmmod.LLM, role: str, delay_s: float = 0.0) -> None:
        self.inner, self.role, self.delay_s = inner, role, delay_s

    def invoke(self, role, system, user, schema, timeout_s):
        if role == self.role:
            time.sleep(self.delay_s)  # lets the parallel members that answer instantly finish and be checkpointed
            os.kill(os.getpid(), signal.SIGKILL)
        return self.inner.invoke(role, system, user, schema, timeout_s)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--calls", required=True)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--crash-at")
    ap.add_argument("--crash-delay", type=float, default=0.0)
    ap.add_argument("--threshold", type=int)
    ap.add_argument("--answer")
    a = ap.parse_args(argv)
    corpus.use_arena()
    from langgraph.checkpoint.sqlite import SqliteSaver

    from .graph import Council

    rec = next(r for r in corpus.rounds() if r.round_id == a.round)
    inp = inputs.from_corpus(rec, corpus.events())
    llm: llmmod.LLM = llmmod.CallLog(llmmod.RecordedLLM(a.round), __import__("pathlib").Path(a.calls))
    if a.crash_at:
        llm = CrashAt(llm, a.crash_at, a.crash_delay)
    with SqliteSaver.from_conn_string(a.db) as saver:
        council = Council(handwritten.council_config(), llm, checkpointer=saver, approval_threshold_bp=a.threshold)
        if a.answer:
            verdict, who = a.answer.split(":", 1)
            out = council.answer(inp, verdict == "approve", who)
        else:
            out = council.run(inp)
        waiting = "__interrupt__" in out
        res = None if waiting else out["result"]
        print(json.dumps({
            "waiting_for_approval": waiting,
            "interrupt": [i.value for i in out["__interrupt__"]] if waiting else None,
            "coefficients": res and res["trend"]["coefficients"], "final_bp": res and res["trend"]["final_bp"],
            "actions": res and res["decision"]["actions"],
            "audit_ok": (not waiting) and __import__("council_graph_bench.graph", fromlist=["x"]).verify_chain(out["audit"]),
            "audit_nodes": None if waiting else [e["node"] for e in out["audit"]],
        }, default=str))  # fmt: skip


if __name__ == "__main__":
    main(sys.argv[1:])
