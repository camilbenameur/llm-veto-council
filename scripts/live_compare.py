"""Live comparison: arena's hand-written council and the LangGraph council, on the SAME model.

Both implementations talk to one OpenAI-compatible chat-completions endpoint (a local llama-server, vLLM, a hosted
API). The hand-written council reaches it through arena's `Runner` seam (`LLMRunner`), the graph through the `LLM`
seam; the very same client object serves both, so one spending cap and one set of sampling settings apply.

Items (nothing is invented here): 12 stratified recorded rounds (their snapshots; the model answers for itself)
and the synthetic scenarios that have no scripted reply (scripted faults cannot be injected into a real model).

    python scripts/live_compare.py --base-url http://127.0.0.1:18080/v1 --model my-model --dry-run
    python scripts/live_compare.py --base-url http://127.0.0.1:18080/v1 --model my-model \
        --extra-body '{"chat_template_kwargs": {"reasoning_effort": "low"}}' --timeout-s 600

Results are written after every item to results/live-<model>.json (and a summary to results/live-<model>.md); a
second run with the same arguments skips the items already done (--restart starts over). The two implementations
run one after the other on each item, in alternating order, so that a server-side prompt cache favours neither.
Temperature 0 and seed 0 are sent (--temperature, --seed, --no-seed), but a server that batches parallel requests
(llama-server with several slots, vLLM) does not give the same answer twice. `--control handwritten` (or `graph`)
runs one implementation twice on each item instead, into results/live-<model>-control-<impl>.json: its rate of
differing decisions is the noise floor against which the comparison is read. `--max-usd` caps spending for priced APIs
(with --price-in / --price-out per million tokens, required: a cap without prices never triggers); the default 0 is
for a server on this machine, which costs nothing. A server elsewhere needs a cap and prices.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.dont_write_bytecode = True

from llm_veto_council import bench, corpus, graph, handwritten, inputs, llm as llmmod, outcome, scenarios  # noqa: E402


def pick_rounds(recs):
    """12 rounds: 3 around the jobs-report release (the only recorded brakes), 3 bar rounds without brake, 3 veto
    rounds without brake, 3 with open positions. Deterministic: the first ones in time order."""
    called = [r for r in recs if r.trend and r.trend["council_called"]]
    nfp = [r for r in called if r.trend["coefficients"]][:3]
    used = {r.round_id for r in nfp}
    rest = [r for r in called if r.round_id not in used]
    bar = [r for r in rest if r.kind == "bar" and not any(r.trend["exposure_bp"].values())][:3]
    veto = [r for r in rest if r.kind == "veto" and not any(r.trend["exposure_bp"].values())][:3]
    held = [r for r in rest if any(r.trend["exposure_bp"].values())][:3]
    return nfp + bar + veto + held


class Tally:
    """Wraps the shared client for one (item, implementation): roles called, tokens, replies without an answer."""

    def __init__(self, inner: llmmod.LLM) -> None:
        self.inner = inner
        self.calls: list[str] = []
        self.input_tokens = self.output_tokens = 0
        self.reply_errors: list[str] = []
        self.budget_stop: str | None = None
        self._lock = threading.Lock()

    def invoke(self, role: str, system: str, user: str, schema: dict[str, Any], timeout_s: float) -> llmmod.LLMReply:
        with self._lock:
            self.calls.append(role)
        try:
            r = self.inner.invoke(role, system, user, schema, timeout_s)
        except llmmod.BudgetExceeded as exc:
            self.budget_stop = str(exc)  # the graph turns any exception into a failed member: remember it here
            raise
        with self._lock:
            self.input_tokens += r.input_tokens
            self.output_tokens += r.output_tokens
            if r.structured is None:
                self.reply_errors.append(f"{role}: {r.error}"[:160])
        return r


def brief(coeffs: Any) -> dict[str, Any]:
    return {k: (v.get("c", v) if isinstance(v, dict) else v) for k, v in sorted((coeffs or {}).items())}


def side(o: outcome.Outcome, t: Tally, state: dict[str, Any] | None) -> dict[str, Any]:
    out = {
        "coefficients": brief(o.coefficients), "final_bp": o.final_bp, "calls": len(t.calls), "roles": sorted(t.calls),
        "input_tokens": t.input_tokens, "output_tokens": t.output_tokens, "seconds": round(o.seconds, 2),
        "reply_errors": t.reply_errors, "member_errors": [[m, e] for m, e in o.members if e],
        "president_error": o.president_error,
    }  # fmt: skip
    if state is not None:  # graph runs only
        out |= {"audit_chain_ok": graph.verify_chain(state["audit"]), "audit_entries": len(state["audit"])}
    return out


LABELS = {"handwritten": "hand-written", "handwritten-repeat": "hand-written (repeat)", "graph": "graph", "graph-repeat": "graph (repeat)"}


def sides(doc: dict[str, Any]) -> tuple[str, str]:
    """Row keys of the two runs on each item: both implementations, or one implementation and its repeat."""
    impl = doc["config"].get("control")
    return (impl, f"{impl}-repeat") if impl else ("handwritten", "graph")


def same_brakes(row: dict[str, Any], a: str, b: str) -> bool:
    """Same brake level per instrument, same final targets, same orders: the decision is the same even when the
    president's reason text or validity differ (both are part of the full coefficients)."""
    return row["agree"] or (row[a]["coefficients"] == row[b]["coefficients"] and set(row["differences"]) <= {"coefficients"})


def run_side(name: str, inp: Any, tally: Tally, cfg: Any) -> tuple[outcome.Outcome, dict[str, Any] | None]:
    if name.startswith("handwritten"):
        return outcome.run_handwritten(inp, tally, cfg), None
    return outcome.run_graph(graph.Council(cfg, tally), inp, tally)


def cases(args: argparse.Namespace) -> list[tuple[str, Any]]:
    corpus.use_arena()
    evs, recs = corpus.events(), corpus.rounds()
    base = scenarios.base_inputs()
    specs = [s for s in json.loads((corpus.DATA / "scenarios.json").read_text())["scenarios"] if not s["scripts"] and s["veto"]]
    out = [(f"corpus:{r.round_id}", inputs.from_corpus(r, evs)) for r in pick_rounds(recs)]
    out += [(f"scenario:{s['id']}", scenarios.to_inputs(s, base, 9_100_000 + k)[0]) for k, s in enumerate(specs)]
    if args.only:
        missing = set(args.only) - {label for label, _ in out}
        if missing:
            sys.exit(f"unknown item(s): {', '.join(sorted(missing))}")
        out = [(label, inp) for label, inp in out if label in args.only]
    out = out[: args.limit] if args.limit else out
    if args.repeat > 1:  # each repetition is its own row, labelled <item>#<k>
        out = [(f"{label}#{k}", inp) for label, inp in out for k in range(1, args.repeat + 1)]
    return out


def estimate_calls(cfg: Any, inp: Any) -> int:
    """Model calls one implementation makes on this item, by running the graph on instant scripted answers."""
    fake = llmmod.FakeLLM()
    graph.Council(cfg, fake).run(inp)
    return len(fake.calls)


def summarize(doc: dict[str, Any]) -> dict[str, Any]:
    rows = doc["rows"]

    def total(impl: str, key: str) -> Any:
        return sum(r[impl][key] for r in rows)

    a, b = sides(doc)
    s: dict[str, Any] = {"items": len(rows), "agree": sum(r["agree"] for r in rows),
                         "same_brakes_and_targets": sum(same_brakes(r, a, b) for r in rows)}  # fmt: skip
    if not doc["config"].get("control"):
        s |= {"audit_questions_answered": doc["audit"], "graph_audit_chain_ok": sum(r["graph"]["audit_chain_ok"] for r in rows)}
    for impl in sides(doc):
        s[impl] = {
            "calls": total(impl, "calls"), "input_tokens": total(impl, "input_tokens"), "output_tokens": total(impl, "output_tokens"),
            "seconds": round(total(impl, "seconds"), 1), "reply_errors": sum(len(r[impl]["reply_errors"]) for r in rows),
            "member_or_president_errors": sum(len(r[impl]["member_errors"]) + bool(r[impl]["president_error"]) for r in rows),
        }  # fmt: skip
    return s


def markdown(doc: dict[str, Any]) -> str:
    c, s, rows = doc["config"], doc["summary"], doc["rows"]
    a, b = sides(doc)
    hw, g = s[a], s[b]
    lines = [
        f"# Live {'control run (' + LABELS[a] + ' twice)' if c.get('control') else 'comparison'}: {c['model']}", "",
        f"Endpoint `{c['base_url']}`, member model `{c['model']}`, president model `{c['president_model']}`, "
        f"extra body `{json.dumps(c['extra_body'])}`, temperature {c['temperature']}, seed {c['seed']}.",
        f"{s['items']} items done, {len(doc['plan'])} planned" + (f". Stopped: {doc['stopped']}" if doc["stopped"] else "."), "",
        f"Decisions (coefficients, final targets, orders) identical on **{s['agree']} of {s['items']}** items; "
        f"same brake levels, targets and orders on {s['same_brakes_and_targets']} (the remaining difference is the "
        "president's free-text reason and validity).",
    ]  # fmt: skip
    if not c.get("control"):
        lines.append(f"Audit questions answered (of 12): hand-written {s['audit_questions_answered']['handwritten']}, graph "
                     f"{s['audit_questions_answered']['graph']}; graph hash chain valid on {s['graph_audit_chain_ok']} of {s['items']} rounds.")  # fmt: skip
    head = (LABELS[a], LABELS[b])
    lines += [
        "", f"| | {head[0]} | {head[1]} |", "|---|---|---|",
        f"| model calls | {hw['calls']} | {g['calls']} |",
        f"| input tokens | {hw['input_tokens']} | {g['input_tokens']} |",
        f"| output tokens | {hw['output_tokens']} | {g['output_tokens']} |",
        f"| wall time (s) | {hw['seconds']} | {g['seconds']} |",
        f"| replies without a usable answer | {hw['reply_errors']} | {g['reply_errors']} |",
        f"| members or president rejected by the parser | {hw['member_or_president_errors']} | {g['member_or_president_errors']} |", "",
        f"| item | called | {head[0]} | {head[1]} | same |", "|---|---|---|---|---|",
    ]  # fmt: skip
    for r in rows:
        lines.append(f"| {r['case']} | {r['council_called']} | `{json.dumps(r[a]['coefficients'])}` | "
                     f"`{json.dumps(r[b]['coefficients'])}` | {'yes' if r['agree'] else 'no: ' + ', '.join(r['differences'])} |")  # fmt: skip
    return "\n".join(lines) + "\n"


def save(out: Path, doc: dict[str, Any]) -> None:
    doc["summary"] = summarize(doc)
    out.parent.mkdir(parents=True, exist_ok=True)
    for path, text in ((out, json.dumps(doc, indent=1) + "\n"), (out.with_suffix(".md"), markdown(doc))):
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text)
        os.replace(tmp, path)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:18080/v1")
    ap.add_argument("--model", required=True, help="model name of the three members")
    ap.add_argument("--president-model", help="default: the same as --model (a different president would measure the model)")
    ap.add_argument("--extra-body", default="{}", help="JSON merged into every request body")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY", help="environment variable holding the key (optional for local servers)")
    ap.add_argument("--max-usd", type=float, default=0.0, help="spending cap in USD, enforced only with --price-in/--price-out (refused without them); 0 (default) is for a server on this machine")
    ap.add_argument("--price-in", type=float, default=0.0, help="USD per million input tokens")
    ap.add_argument("--price-out", type=float, default=0.0, help="USD per million output tokens")
    ap.add_argument("--server-info", help="free text recorded in the result file: model file and its sha256, quantisation, server build "
                    "and command line, so that the run can be set up again")
    ap.add_argument("--timeout-s", type=float, help="per-call timeout for members and president (default: the council config's)")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-seed", action="store_true", help="do not send a seed")
    ap.add_argument("--no-structured", action="store_true", help="do not send response_format (the prompt alone asks for JSON)")
    ap.add_argument("--control", choices=("handwritten", "graph"),
                    help="run this implementation twice on each item (noise floor of the comparison)")
    ap.add_argument("--only", nargs="+", metavar="ITEM", help="only these items, e.g. corpus:1795896000")
    ap.add_argument("--repeat", type=int, default=1, help="run each item N times (one row per repetition)")
    ap.add_argument("--limit", type=int, help="only the first N items")
    ap.add_argument("--out", type=Path, help="default: results/live-<model>.json")
    ap.add_argument("--restart", action="store_true", help="ignore an existing output file")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and the number of calls; nothing is sent")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    if a.repeat < 1:
        sys.exit("--repeat must be at least 1")
    president_model = a.president_model or a.model
    try:
        extra = json.loads(a.extra_body)
        assert isinstance(extra, dict)
    except (ValueError, AssertionError):
        sys.exit("--extra-body must be a JSON object")
    stem = f"live-{re.sub(r'[^A-Za-z0-9._-]+', '-', a.model)}" + (f"-control-{a.control}" if a.control else "")
    out = a.out or ROOT / "results" / f"{stem}.json"
    corpus.use_arena()
    cfg = handwritten.council_config()
    if a.timeout_s:
        cfg = dataclasses.replace(cfg, member_timeout_s=a.timeout_s, president_timeout_s=a.timeout_s)
    items = cases(a)
    est = [estimate_calls(cfg, inp) for _, inp in items]
    print(f"{len(items)} items x 2 {'runs of the ' + a.control + ' council' if a.control else 'implementations'} = {2 * sum(est)} model calls at most "
          f"(members x3 + president on each item where the council is called); output {out}")  # fmt: skip
    for (label, _), n in zip(items, est):
        print(f"  {label}: {n} calls per implementation")
    if a.dry_run:
        return 0
    try:
        llmmod.check_spending_setup(a.base_url, a.max_usd, a.price_in, a.price_out)
    except ValueError as exc:
        sys.exit(str(exc))

    config = {"base_url": a.base_url, "model": a.model, "president_model": president_model, "extra_body": extra,
              "temperature": a.temperature, "seed": None if a.no_seed else a.seed, "structured": not a.no_structured,
              "timeout_s": a.timeout_s, "max_tokens": a.max_tokens}  # fmt: skip
    # each option is recorded only when used, so that files written before it existed still resume
    if a.server_info:
        config["server_info"] = a.server_info
    if a.control:
        config["control"] = a.control
    if a.only:
        config["only"] = sorted(a.only)
    if a.repeat > 1:
        config["repeat"] = a.repeat
    doc: dict[str, Any] = {"config": config, "plan": [label for label, _ in items], "rows": [], "stopped": None, "audit": {}}
    if out.exists() and not a.restart:
        prev = json.loads(out.read_text())
        if prev["config"] != config:
            sys.exit(f"{out} was written with other settings; use --restart or another --out")
        doc["rows"] = prev["rows"]
    done = {r["case"] for r in doc["rows"]}

    base_cov = next(r for r in corpus.rounds() if r.round_id == 1796387400)
    cov = bench.coverage(cfg, base_cov, inputs.from_corpus(base_cov, corpus.events()))
    doc["audit"] = {"handwritten": sum(q["handwritten"] for q in cov), "graph": sum(q["graph"] for q in cov)}

    provider = llmmod.OpenAICompatLLM(
        a.base_url, {"member": a.model, "president": president_model}, max_usd=a.max_usd, price_in_usd_per_mtok=a.price_in,
        price_out_usd_per_mtok=a.price_out, api_key_env=a.api_key_env, extra_body=extra, max_tokens=a.max_tokens,
        temperature=a.temperature, seed=None if a.no_seed else a.seed, structured=not a.no_structured,
    )  # fmt: skip
    t_start = time.monotonic()
    for k, (label, inp) in enumerate(items):
        if label in done:
            continue
        names = sides(doc)
        tallies = {n: Tally(provider) for n in names}
        try:
            res: dict[str, Any] = {}
            for n in names if k % 2 == 0 else names[::-1]:
                res[n] = run_side(n, inp, tallies[n], cfg)
        except llmmod.BudgetExceeded as exc:
            doc["stopped"] = str(exc)
            break
        stop = next((t.budget_stop for t in tallies.values() if t.budget_stop), None)
        if stop:  # swallowed by the graph as a failed member: the item is not valid
            doc["stopped"] = stop
            break
        (first, s1), (second, s2) = res[names[0]], res[names[1]]
        diff = first.diff(second, outcome.DECISION_FIELDS)
        row = {"case": label, "kind": inp.kind, "council_called": first.council_called, "agree": not diff, "differences": diff,
               names[0]: side(first, tallies[names[0]], s1), names[1]: side(second, tallies[names[1]], s2)}  # fmt: skip
        doc["rows"].append(row)
        save(out, doc)
        print(f"[{len(doc['rows'])}/{len(items)}] {label}: {'same' if not diff else 'DIFFERENT ' + ','.join(diff)}"
              f" ({time.monotonic() - t_start:.0f} s elapsed)", flush=True)  # fmt: skip
    save(out, doc)
    print(f"written {out} and {out.with_suffix('.md')}" + (f"; stopped: {doc['stopped']}" if doc["stopped"] else ""))
    return 1 if doc["stopped"] else 0


if __name__ == "__main__":
    sys.exit(main())
