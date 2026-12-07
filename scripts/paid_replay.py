"""PAID replay: 12 stratified recorded rounds + the scenarios, through BOTH implementations, same provider, same model.

NOT RUN by the author of this repository. It spends real money and needs OPENAI_API_KEY.

    python scripts/paid_replay.py --max-usd 2.00 --dry-run          # lists the plan, calls nothing, needs no key
    python scripts/paid_replay.py --max-usd 2.00 --i-accept-spending # the paid run

Safeguards: the cap is checked BEFORE each call against that call's worst case (`OpenAICompatLLM`), one shared cap for
both implementations; the President defaults to the SAME small model as the members (a replay with a different
President would measure the model, not the framework); the run stops at the first BudgetExceeded and writes what
it has. Results go to results/paid-<n>.json, never into the README by hand: copy numbers from that file only.
The scenarios' scripted faults cannot be injected into a real model, so only the scenarios without a scripted
reply are replayed (their snapshots change, the model answers for itself).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.dont_write_bytecode = True

from council_graph_bench import corpus, graph, handwritten, inputs, llm as llmmod, outcome, scenarios  # noqa: E402

MODELS = {"member": "member-model", "alt": "member-model", "president": "president-model"}


def pick_rounds(recs):
    """12 rounds: 3 around the NFP release (the only recorded brakes), 3 bar rounds without brake, 3 veto rounds
    without brake, 3 with open positions. Deterministic: the first ones in time order."""
    called = [r for r in recs if r.trend and r.trend["council_called"]]
    nfp = [r for r in called if r.trend["coefficients"]][:3]
    used = {r.round_id for r in nfp}
    rest = [r for r in called if r.round_id not in used]
    bar = [r for r in rest if r.kind == "bar" and not any(r.trend["exposure_bp"].values())][:3]
    veto = [r for r in rest if r.kind == "veto" and not any(r.trend["exposure_bp"].values())][:3]
    held = [r for r in rest if any(r.trend["exposure_bp"].values())][:3]
    return nfp + bar + veto + held


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--president", choices=sorted(MODELS), default="member")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--i-accept-spending", action="store_true")
    a = ap.parse_args()
    corpus.use_arena()
    cfg = handwritten.council_config()
    evs, recs = corpus.events(), corpus.rounds()
    chosen = pick_rounds(recs)
    specs = [s for s in json.loads((corpus.DATA / "scenarios.json").read_text())["scenarios"] if not s["scripts"] and s["veto"]]
    plan = [f"corpus:{r.round_id} ({r.kind})" for r in chosen] + [f"scenario:{s['id']}" for s in specs]
    calls = 2 * 4 * len(plan)
    print(f"{len(plan)} cases x 2 implementations = at most {calls} model calls, cap {a.max_usd} USD, President {MODELS[a.president]}")
    print("\n".join(plan))
    if a.dry_run:
        return
    if not a.i_accept_spending or not os.environ.get("OPENAI_API_KEY"):
        sys.exit("refused: needs --i-accept-spending and OPENAI_API_KEY (use --dry-run to only see the plan)")
    provider = llmmod.OpenAICompatLLM({"member": MODELS["member"], "president": MODELS[a.president]}, a.max_usd)
    base = scenarios.base_inputs()
    cases = [(f"corpus:{r.round_id}", inputs.from_corpus(r, evs)) for r in chosen]
    cases += [(f"scenario:{s['id']}", scenarios.to_inputs(s, base, 9_100_000 + k)[0]) for k, s in enumerate(specs)]
    rows, stopped = [], None
    for label, inp in cases:
        try:
            hw = outcome.run_handwritten(inp, provider, cfg)
            g, _ = outcome.run_graph(graph.Council(cfg, provider), inp, provider)
        except llmmod.BudgetExceeded as exc:
            stopped = str(exc)
            break
        rows.append({"case": label, "differences": hw.diff(g, outcome.DECISION_FIELDS), "handwritten": hw.coefficients and list(hw.coefficients),
                     "graph": g.coefficients and list(g.coefficients), "handwritten_seconds": hw.seconds, "graph_seconds": g.seconds})  # fmt: skip
    out = ROOT / "results" / f"paid-{len(list((ROOT / 'results').glob('paid-*.json'))) + 1}.json"
    out.write_text(json.dumps({"president": MODELS[a.president], "spent_usd_estimate": provider.spent_usd, "stopped": stopped, "rows": rows}, indent=1))
    print("written", out)


if __name__ == "__main__":
    main()
