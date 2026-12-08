"""The free comparison (recorded replies and scripted fakes, no model, no cost).

    python -m llm_veto_council.bench [--out results/bench.json]

Everything printed is measured by this run; nothing is estimated.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from . import corpus, graph, handwritten, inputs, llm as llmmod, outcome, scenarios

ROOT = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------------------------------ lines of code


def code_lines(src: str, first: int, last: int, tree: ast.AST) -> int:
    """Lines of [first, last] that are code: not blank, not a comment, not a docstring."""
    doc: set[int] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef | ast.ClassDef | ast.Module) and ast.get_docstring(n, clean=False) is not None:
            d = n.body[0]
            doc.update(range(d.lineno, d.end_lineno + 1))
    lines = src.splitlines()
    return sum(1 for k in range(first, last + 1) if k not in doc and lines[k - 1].strip() and not lines[k - 1].strip().startswith("#"))


def loc_report() -> dict[str, Any]:
    arena_file = corpus.arena_path() / "arena" / "perp" / "trend_council.py"
    a_src = arena_file.read_text()
    a_tree = ast.parse(a_src)
    td = next(n for n in a_tree.body if isinstance(n, ast.ClassDef) and n.name == "TrendDecider")
    vm = next(n for n in a_tree.body if isinstance(n, ast.ClassDef) and n.name == "VetoMemberDecider")
    hand = code_lines(a_src, td.lineno, td.end_lineno, a_tree)
    hand_methods = {f.name: code_lines(a_src, f.lineno, f.end_lineno, a_tree) for f in td.body if isinstance(f, ast.FunctionDef)}
    g_file = Path(graph.__file__)
    g_src = g_file.read_text()
    g_tree = ast.parse(g_src)
    build = next(n for n in g_tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_graph")
    nested = {f.name: code_lines(g_src, f.lineno, f.end_lineno, g_tree) for f in build.body if isinstance(f, ast.FunctionDef)}
    top = {n.name: code_lines(g_src, n.lineno, n.end_lineno, g_tree) for n in g_tree.body if isinstance(n, ast.FunctionDef | ast.ClassDef)}
    total = code_lines(g_src, 1, len(g_src.splitlines()), g_tree)
    core = ("timeout_s", "ceiling", "call", "gate", "route", "member", "president", "resolve", "plan")
    extra_nested = ("risk", "approval", "audit")
    extra_top = ("chain", "verify_chain", "serialize_inputs", "Council", "StaleInputs")
    core_n = sum(nested[k] for k in core)
    extra_n = sum(nested[k] for k in extra_nested) + sum(top[k] for k in extra_top)
    return {
        "handwritten_TrendDecider_code_lines": hand,
        "handwritten_by_method": hand_methods,
        "graph_py_code_lines_total": total,
        "graph_nodes_equivalent_to_handwritten": core_n,
        "graph_nodes_without_handwritten_equivalent": extra_n,
        "graph_by_function": {**nested, **top},
        "note": "arena's pure functions (parse_*, merge_brakes, plan_actions...) are imported by both and counted in neither",
    }


# ------------------------------------------------------------------------------------------ audit coverage


def coverage(cfg: Any, rec: Any, inp: Any) -> list[dict[str, Any]]:
    """For each question an auditor may ask about one round: can it be answered from what each implementation
    records? Every answer is computed from the artefacts of a real run, none is a constant. The questions are this
    bench's own checklist, not a standard, and five of them are about features only the graph has: for the
    hand-written council the answer is whether any recorded field (or, for the resume question, any method) of
    that kind exists.

    The graph is run twice: once plainly, and once with an approval threshold of 1 bp on a SQLite checkpoint,
    parked at the approval by one `Council`, then answered and finished by another `Council` with a fresh model
    double. That second run answers the human-approval question (a decision is on the trail) and the resume
    question (it ends without one model call: the members and the president answered before the park)."""
    from arena.perp.trend_council import TrendDecider
    from langgraph.checkpoint.sqlite import SqliteSaver

    hw = outcome.run_handwritten(inp, llmmod.RecordedLLM(rec.round_id), cfg).raw
    c, t = hw.extra["council"], hw.extra["trend"]
    rec_keys = set(hw.council[0]) if hw.council else set()
    hw_keys = {k.lower() for k in set(c) | set(t) | rec_keys | set(rec.payload)}

    def hw_has(*words: str) -> bool:
        return any(w in k for k in hw_keys for w in words)

    hw_can_resume = any(w in name.lower() for name in dir(TrendDecider) for w in ("resume", "checkpoint"))
    state = graph.Council(cfg, llmmod.RecordedLLM(rec.round_id)).run(inp)
    nodes = {e["node"]: e["data"] for e in state["audit"]}
    members = [e["data"] for e in state["audit"] if e["node"] == "member"]
    journal_hash = "message_sha256" in rec.payload  # production journals it in round_data (outside the decider)
    tampered = json.loads(json.dumps(state["audit"]))
    tampered[-1]["data"] = {"edited": True}
    with tempfile.TemporaryDirectory(prefix="cgb-coverage-") as tmp, SqliteSaver.from_conn_string(f"{tmp}/c.sqlite") as saver:
        parked = graph.Council(cfg, llmmod.RecordedLLM(rec.round_id), checkpointer=saver, approval_threshold_bp=1).run(inp)
        later = llmmod.RecordedLLM(rec.round_id)  # a new process would build a new double
        done = graph.Council(cfg, later, checkpointer=saver, approval_threshold_bp=1).answer(inp, True, "coverage-check")
    approval = next((e["data"] for e in done.get("audit", []) if e["node"] == "approval"), {})
    asked_and_answered = "__interrupt__" in parked and approval == {"required": True, "approved": True, "approver": "coverage-check"}
    resumed = (
        "__interrupt__" in parked and later.calls == [] and graph.verify_chain(done.get("audit", []))
        and done.get("result", {}).get("trend", {}).get("final_bp") == state["result"]["trend"]["final_bp"]
    )  # fmt: skip
    rows = [
        ("Which prompt text did each member run (hash)?", "persona_sha256" in rec_keys and "prompts_sha256" in c, "persona_sha256" in members[0] and "prompts_sha256" in nodes["gate"]),
        ("What exact input message did the members receive (hash)?", journal_hash, "message_sha256" in members[0]),
        ("What did each member answer (normalised opinion)?", "opinion" in rec_keys, "opinion" in members[0]),
        ("Digest of each raw model reply?", "stream_sha256" in rec_keys, "stream_sha256" in members[0] and "reply_sha256" in members[0]),
        ("Cost, tokens and latency of each call?", {"cost_uusd", "input_tokens", "latency_ms"} <= rec_keys, {"cost_uusd", "input_tokens", "latency_ms"} <= set(members[0])),
        ("What did the President decide, with its justification?", "justification" in t and "validity_h" in t, "decision" in nodes["president"]),
        ("Which brakes were in force BEFORE the round?", hw_has("prior", "before"), bool(nodes["resolve"].get("prior") is not None)),
        ("Which brakes are in force AFTER the round, and why?", "coefficients" in t, "brakes" in nodes["resolve"]),
        ("Which deterministic policy checks ran, with their result?", hw_has("violation", "policy_check", "compliance"), "violations" in nodes["risk"]),
        ("Was a human asked, who answered, what?", hw_has("approv", "approver"), asked_and_answered),
        ("Is the record of the round tamper-evident (hash chain)?", hw_has("prev_hash", "chain"), graph.verify_chain(state["audit"]) and not graph.verify_chain(tampered)),
        ("Can the round be resumed from the state after each step?", hw_can_resume, resumed),
    ]  # fmt: skip
    return [{"question": q, "handwritten": bool(a), "graph": bool(b)} for q, a, b in rows]


# ------------------------------------------------------------------------------------------ main


def pct(v: list[float], q: float) -> float:
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "bench.json")
    a = ap.parse_args(argv)
    corpus.use_arena()
    from langgraph.checkpoint.sqlite import SqliteSaver

    cfg = handwritten.council_config()
    evs, recs = corpus.events(), corpus.rounds()
    base = scenarios.base_inputs()
    specs = json.loads((corpus.DATA / "scenarios.json").read_text())["scenarios"]

    # 1. agreement and timings on the recorded rounds and on the scenarios
    cases = []  # (label, inputs, make_llm)
    for r in recs:
        cases.append((f"corpus:{r.round_id}", inputs.from_corpus(r, evs), (lambda rid=r.round_id: llmmod.RecordedLLM(rid)), r))
    for k, sp in enumerate(specs):
        inp, _ = scenarios.to_inputs(sp, base, 9_000_000 + k)
        cases.append((f"scenario:{sp['id']}", inp, (lambda sp=sp, k=k: scenarios.to_inputs(sp, base, 9_000_000 + k)[1]), sp))
    tmpdir = Path(tempfile.mkdtemp(prefix="cgb-bench-"))
    warm = cases[0]
    outcome.run_handwritten(warm[1], warm[2](), cfg)
    graph.Council(cfg, warm[2]()).run(warm[1])
    t_hw, t_g, t_gdb, rows = [], [], [], []
    with SqliteSaver.from_conn_string(str(tmpdir / "bench.sqlite")) as saver:
        for label, inp, mk, src in cases:
            l1, l2, l3 = mk(), mk(), mk()
            hw = outcome.run_handwritten(inp, l1, cfg, workroot=tmpdir)
            g, st = outcome.run_graph(graph.Council(cfg, l2), inp, l2)
            gdb, _ = outcome.run_graph(graph.Council(cfg, l3, checkpointer=saver), inp, l3)
            d = hw.diff(g)
            assert gdb.diff(g) == [], (label, gdb.diff(g))  # the checkpointer changes nothing in the result
            rows.append({"case": label, "differences": d, "called": hw.council_called, "brakes": len(hw.coefficients)})
            if hw.council_called:  # the rounds where models are involved
                t_hw.append(hw.seconds * 1000)
                t_g.append(g.seconds * 1000)
                t_gdb.append(gdb.seconds * 1000)
    corp = [r for r in rows if r["case"].startswith("corpus")]
    scen = [r for r in rows if r["case"].startswith("scenario")]
    pct_sum = lambda v: {"median_ms": round(statistics.median(v), 2), "p95_ms": round(pct(v, 0.95), 2), "n": len(v)}  # noqa: E731
    nfp = next(r for r in recs if r.round_id == 1796387400)

    # 2. resume after SIGKILL, measured in separate processes
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}:{corpus.arena_path()}", "PYTHONDONTWRITEBYTECODE": "1"}

    def proc(name: str, *args: str) -> tuple[int, list[str]]:
        calls = tmpdir / f"{name}.calls"
        p = subprocess.run([sys.executable, "-m", "llm_veto_council.resume_demo", "--db", str(tmpdir / "r.sqlite"), "--calls", str(calls),
                            "--round", "1796387400", *args], capture_output=True, text=True, env=env, cwd=ROOT)  # fmt: skip
        return p.returncode, calls.read_text().split() if calls.exists() else []

    rc1, calls1 = proc("kill", "--crash-at", "president")
    rc2, calls2 = proc("resume")
    result = {
        "date": "2026-12-07",
        "agreement": {
            "corpus_rounds": len(corp), "corpus_identical_all_fields": sum(1 for r in corp if not r["differences"]),
            "corpus_text_only_differences": [r for r in corp if r["differences"]],
            "scenarios": len(scen), "scenarios_identical_all_fields": sum(1 for r in scen if not r["differences"]),
            "scenario_differences": [r for r in scen if r["differences"]],
            "corpus_rounds_with_a_brake": sum(1 for r in corp if r["brakes"]),
            "scenarios_with_a_brake": sum(1 for r in scen if r["brakes"]),
        },
        "latency_with_instant_models": {
            "handwritten": pct_sum(t_hw), "graph_no_checkpoint": pct_sum(t_g), "graph_sqlite_sync_checkpoint": pct_sum(t_gdb),
            "note": "rounds where the council is called; models answer instantly (recorded or scripted), so these are orchestration costs only",
        },
        "loc": loc_report(),
        "audit_coverage": coverage(cfg, nfp, inputs.from_corpus(nfp, evs)),
        "resume": {
            "killed_process_return_code": rc1, "calls_before_kill": calls1, "calls_after_resume": calls2, "resume_return_code": rc2,
            "calls_of_an_uninterrupted_round": 4,
        },
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
