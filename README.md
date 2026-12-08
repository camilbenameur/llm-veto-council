# llm-veto-council

[![CI](https://github.com/camilbenameur/llm-veto-council/actions/workflows/ci.yml/badge.svg)](https://github.com/camilbenameur/llm-veto-council/actions/workflows/ci.yml)

**LLM agents that can only reduce a trading position, run as a LangGraph state graph with an optional human approval gate, crash-safe checkpoints and a hash-chained audit trail.**

A rule-based strategy sets a target position every four hours. Three LLM agents (a news watcher, a data controller, a risk advocate) give their opinions in parallel, then a president agent decides; all it can do is keep, halve or cancel the target. The graph around the agents adds what a regulated setting expects from an automated decision:

- **Bounded role:** the models act only through one parsed output, and a deterministic risk check runs after them. The bound is structural, not a claim about any model: in `tests/test_hostile_input.py` scripted models that obey injected instructions still cannot raise a target above the engine's.
- **Human approval gate (opt-in):** off unless `approval_threshold_bp` is set. Above it the round stops and waits for an answer, which can come from another process; a refusal leaves the round reduce-only. The approver's name is recorded but not checked against anyone (any non-empty string counts), so this is not a four-eyes control. No result below uses it.
- **Crash recovery:** state is saved in SQLite after every step; a killed round resumes without repeating finished model calls.
- **Audit trail:** when a round finishes, the last node hashes its recorded steps into a chain (written to `audit_dir` if given). An edited entry, or one removed at the start or in the middle, is detected; a trail cut short at its end is not. A round that is killed or parked at an approval has no chain yet: its state is in the checkpoint.

## Architecture

![Architecture: round inputs, gate, three parallel members, president, merge, risk check, human approval, orders and audit, with SQLite checkpoints and a hash-chained audit log](docs/architecture.svg)

## Results

This is a proof of concept taken directly from [arena](https://github.com/camilbenameur/arena), a paper-trading project where the same council is hand-written Python. Arena's parsers, prompts and trading rules are imported unchanged, so the comparison below measures the orchestration only. Offline run: 102 recorded rounds (2026-11-28 to 2026-12-07) and 30 seeded synthetic scenarios, with recorded or scripted model replies.

| Measure | Result | How |
|---|---|---|
| Same decisions as arena, recorded rounds | 101 of 102 | coefficients, final targets, orders; the one difference is the text of an error message |
| Same decisions as arena, scenarios | 29 of 30 | the other is a target above arena's position limit, which the graph's risk node clamps |
| Audit questions answered | graph 12 of 12, hand-written 7 of 12 | a 12-question checklist written by the author, so a features list rather than a standard; five questions are about features only the graph has, so the gap is by construction. Each answer is computed from the artefacts of a real run, none is typed in (the approval and resume answers come from a round parked and finished by two separate objects) |
| Orchestration cost | median 90 ms hand-written, 57 ms graph, 480 ms graph with a synchronous SQLite checkpoint (p95 1.45 s) | models answer instantly here, so these are orchestration costs only: checkpointing adds about 400 ms per round, against about 7 minutes per round of model time in the live run below |
| Resume after SIGKILL | 1 model call | process killed before the president; the next process calls only the president (a full round makes 4) |

The member messages the graph builds hash to the journaled `message_sha256` on all 88 rounds where the council was called. Raw output: `results/bench.json`.

## Quickstart

```
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt && uv pip install -e . --no-deps
pytest -q                               # replays the recorded rounds, no network
python -m llm_veto_council.bench        # the comparison, writes results/bench.json
```

Arena is installed from the commit pinned in `requirements.txt`. To use a local checkout instead, set `ARENA_PATH`.

Expect minutes, not seconds: `pytest -q` (137 tests) took 4 minutes on a shared 8-core machine, about 2.5 minutes of CPU, because several tests start real processes and kill them; the bench takes a few minutes more. Neither is hung.

## See it work

Each command below is a separate process; the only thing they share is the SQLite file. The recorded NFP round makes four model calls when it runs uninterrupted.

```
D=$(mktemp -d)
# 1. the process is killed (SIGKILL) just before the president is called: the three members had answered
python -m llm_veto_council.resume_demo --db $D/a.sqlite --calls $D/a.calls --round 1796387400 --crash-at president
cat $D/a.calls                    # the three members, in whatever order they finished
# 2. a new process resumes: only the president is called, the audit chain is valid
python -m llm_veto_council.resume_demo --db $D/a.sqlite --calls $D/b.calls --round 1796387400
cat $D/b.calls                    # president
# 3. with an approval threshold the round parks instead of ending, then another process answers
python -m llm_veto_council.resume_demo --db $D/c.sqlite --calls $D/c.calls --round 1796387400 --threshold 1000
python -m llm_veto_council.resume_demo --db $D/c.sqlite --calls $D/d.calls --round 1796387400 --threshold 1000 --answer approve:alice
```

Step 3 first prints the interrupt, `{"waiting_for_approval": true, "interrupt": [{"round": 1796387400, "increase_bp": 2318, "threshold_bp": 1000, "final_bp": {...}, "brakes": {...}}], ...}`. The answering process makes no model call; it prints the orders (three `open_short`) and `"audit_ok": true`. Two entries of that chain, from the same run:

```
{"round": 1796387400, "seq": 6, "node": "risk", "data": {"final_bp": {"PF_ETHUSD": 0, "PF_LINKUSD": 0, "PF_LTCUSD": -864, "PF_SOLUSD": 0, "PF_XBTUSD": -625, "PF_XRPUSD": -829}, "violations": [], "increase_bp": 2318, "needs_approval": true, "threshold_bp": 1000}, "prev": "037afd764808a2ed21540dba5480df3613dca5cca45dc407fbb22f694142a1c0", "hash": "f09d97dd5df28b9902642598ad1cd8d9db235643d10ebf281220d0185fd365a6"}
{"round": 1796387400, "seq": 7, "node": "approval", "data": {"required": true, "approved": true, "approver": "alice"}, "prev": "f09d97dd5df28b9902642598ad1cd8d9db235643d10ebf281220d0185fd365a6", "hash": "78792e6d5e594c008b231c79ab0037bc47e9ed011446a432c4d87a3a672f11cc"}
```

## Data provenance

`data/` is a frozen extract of the journal of a private paper-trading deployment (the hand-written council in arena): 102 rounds of one portfolio, their member streams, and the config. The journal itself is not published. `data/MANIFEST.json` gives its end position and hash and the sha256 of the extracted events and of each round's `round.json`, so the committed files can be checked against it but not regenerated from public sources: `scripts/extract_corpus.py` is for the owner of that journal. It scrubs what it writes (model names made generic, session ids and local paths dropped from the member streams, none of which any parser reads) and stops if a file still matches its denylist; `tests/test_corpus_clean.py` checks `data/` against the same list. Every number above reproduces from the committed data, not from the original source.

## Live run

`scripts/live_compare.py` sends the same items to both implementations through one OpenAI-compatible endpoint and writes `results/live-<model>.json` and `.md`. With `--control handwritten` it runs the hand-written council twice instead, to measure run-to-run noise: even at temperature 0, a server that batches parallel requests can answer differently from one run to the next.

Run on 7-8 December 2026 with gpt-oss-20b (llama.cpp on CPU, reasoning effort low, temperature 0, seed 0) on 19 items: 12 recorded rounds and 7 of the 30 scenarios. On 2 of the scenarios the council is not called, so 17 items reach the model. A brake is the president's keep, halve or cancel level for one contract; "fully identical" also compares the president's free-text reason and validity.

This is a one-off observation and cannot be regenerated: the GGUF file and its quantisation, the llama.cpp build and the server command line were not recorded, and batching makes answers differ from one run to the next. (The result file now has a `--server-info` option to record them next time.) A run needs a model download of several GB and about 2 hours per implementation on a CPU.

| Pair | Same brakes, targets and orders | Fully identical |
|---|---|---|
| graph vs hand-written | 15 of 19 | 14 of 19 |
| hand-written vs itself (control) | 17 of 19 | 16 of 19 |

Read these totals with the following in mind: 13 of the 19 items have no brake on either side (all 7 scenarios and 6 recorded rounds), so they agree by default. The 6 informative items are 3 rounds around one event (a jobs report) and 3 consecutive four-hour bars with an open position: two market situations, not six independent samples. On those 6, graph vs hand-written give the same brakes, targets and orders on 3, the control on 4.

- One graph difference is by design: in scenario S30 the risk node clamps a target above arena's position limit, as offline.
- The other three are the three recorded rounds with open positions. On two of them the control also disagrees with itself. On the third, repeated with `--only corpus:1795896000 --repeat 5`, the graph cancelled every target in 2 of 6 runs and the hand-written council in none of 8: too few runs to tell whether the graph changes decisions (Fisher's exact test, p = 0.16).
- Both implementations made 68 model calls each, with no unusable reply; the graph's hash chain is valid on all 19 items.

```
python scripts/live_compare.py --base-url http://127.0.0.1:18080/v1 --model gpt-oss-20b \
  --extra-body '{"chat_template_kwargs": {"reasoning_effort": "low"}}' [--control handwritten]
```

## Limits

- The structural bounds hold whatever the models say (the tests show it with models that obey injected text), but nothing here measures how often a real model resists such text.
- It says nothing about trading performance: 84 of the 87 recorded council decisions kept the target unchanged (the 88th called round recorded no decision), and the scenarios are invented.
- The live run is one model and 19 items, with one run per side except the repeated round; the server shared its CPU with another job, so its wall times are not compared.
- The hash chain detects an altered entry and one removed at the start or in the middle, not a trail cut short at its end; it is unsigned, and approvals carry a name given by the caller.
- A resumed round can decide on a market that has moved; arena itself never replays a round cut after a model call.

## License

MIT
