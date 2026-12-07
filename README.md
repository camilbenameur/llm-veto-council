# council-graph-bench

[![CI](https://github.com/camilbenameur/council-graph-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/camilbenameur/council-graph-bench/actions/workflows/ci.yml)

<p align="center"><img src="docs/hero.png" alt="Same council, drawn as a graph: the hand-written council and its LangGraph port give the same decisions on 101 of 102 recorded rounds."></p>

**The hand-written LLM veto council of [arena](https://github.com/camilbenameur/arena), rebuilt as a LangGraph state graph and checked against the original on recorded rounds and scripted faults.**

- The control flow is an explicit graph: a model can only lower a position, through one parsed output.
- Above an exposure threshold the round stops and waits for a named approver, in another process.
- State is checkpointed in SQLite after every step; a killed round resumes without repeating finished model calls.
- Each round leaves a hash-chained audit trail.

Arena's parsers, prompts and trading rules are imported unchanged, so the comparison measures the orchestration only.

## Results

Offline: 102 recorded rounds of one council (2026-11-28 to 2026-12-07) and 30 seeded synthetic scenarios, with recorded or scripted model replies.

| Measure | Result | How |
|---|---|---|
| Same decisions, recorded rounds | 101 of 102 | coefficients, final targets, orders; the one difference is the text of an error message |
| Same decisions, scenarios | 29 of 30 | the other is a target above arena's position limit, which the graph's risk node clamps |
| Audit questions answered | graph 12 of 12, hand-written 7 of 12 | a 12-question checklist; five questions are about features the graph adds |
| Resume after SIGKILL | 1 model call | process killed before the president; the next process calls only the president (a full round makes 4) |

The member messages the graph builds hash to the journaled `message_sha256` on all 88 rounds where the council was called. Raw output: `results/bench.json`.

## Architecture

![Architecture: round inputs, gate, three parallel members, president, merge, risk check, human approval, orders and audit, with SQLite checkpoints and a hash-chained audit log](docs/architecture.svg)

## Quickstart

```
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt && uv pip install -e . --no-deps
pytest -q                               # replays the recorded rounds, no network
python -m council_graph_bench.bench     # the comparison, writes results/bench.json
```

Arena is installed from the commit pinned in `requirements.txt`. To use a local checkout instead, set `ARENA_PATH`.

## Live run

`scripts/live_compare.py` sends the same rounds to both implementations through one OpenAI-compatible endpoint (llama-server, vLLM, a hosted API) and writes `results/live-<model>.json` and `.md`: decisions, agreement, calls, tokens and wall time per implementation. Results with an open-weight model will be added here.

```
python scripts/live_compare.py --base-url http://127.0.0.1:18080/v1 --model gpt-oss-20b --dry-run
```

## Limits

- It says nothing about trading performance: 84 of the 87 recorded council decisions were "no brake", and the scenarios are invented.
- No live model has been run yet, so latency, cost and agreement under model noise are unmeasured.
- The hash chain detects an altered or removed entry, not a trail cut short at its end; it is unsigned, and approvals carry a name given by the caller.
- A resumed round can decide on a market that has moved; arena itself never replays a round cut after a model call.

## License

MIT
