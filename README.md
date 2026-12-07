# llm-veto-council

[![CI](https://github.com/camilbenameur/llm-veto-council/actions/workflows/ci.yml/badge.svg)](https://github.com/camilbenameur/llm-veto-council/actions/workflows/ci.yml)

**LLM agents that can only reduce a trading position, run as a LangGraph state graph with human approval, crash-safe checkpoints and a hash-chained audit trail.**

A rule-based strategy sets a target position every four hours. Three LLM agents (a news watcher, a data controller, a risk advocate) give their opinions in parallel, then a president agent decides; all it can do is keep, halve or cancel the target. The graph around the agents adds what a regulated setting expects from an automated decision:

- **Bounded role:** the models act only through one parsed output, and a deterministic risk check runs after them.
- **Four-eyes approval:** above an exposure limit the round stops and waits for a named approver, who can answer from another process.
- **Crash recovery:** state is saved in SQLite after every step; a killed round resumes without repeating finished model calls.
- **Audit trail:** every step appends to a hash-chained log, so an edited or removed entry is detected.

## Architecture

![Architecture: round inputs, gate, three parallel members, president, merge, risk check, human approval, orders and audit, with SQLite checkpoints and a hash-chained audit log](docs/architecture.svg)

## Results

This is a proof of concept taken directly from [arena](https://github.com/camilbenameur/arena), a paper-trading project where the same council is hand-written Python. Arena's parsers, prompts and trading rules are imported unchanged, so the comparison below measures the orchestration only. Offline run: 102 recorded rounds (2026-11-28 to 2026-12-07) and 30 seeded synthetic scenarios, with recorded or scripted model replies.

| Measure | Result | How |
|---|---|---|
| Same decisions as arena, recorded rounds | 101 of 102 | coefficients, final targets, orders; the one difference is the text of an error message |
| Same decisions as arena, scenarios | 29 of 30 | the other is a target above arena's position limit, which the graph's risk node clamps |
| Audit questions answered | graph 12 of 12, hand-written 7 of 12 | a 12-question checklist; five questions are about features the graph adds |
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

## Live run

`scripts/live_compare.py` sends the same rounds to both implementations through one OpenAI-compatible endpoint (llama-server, vLLM, a hosted API) and writes `results/live-<model>.json` and `.md`: decisions, agreement, calls, tokens and wall time per implementation. Results with an open-weight model will be added here.

```
python scripts/live_compare.py --base-url http://127.0.0.1:18080/v1 --model gpt-oss-20b --dry-run
```

## Limits

- It says nothing about trading performance: 84 of the 87 recorded council decisions kept the target unchanged, and the scenarios are invented.
- No live model has been run yet, so latency, cost and agreement under model noise are unmeasured.
- The hash chain detects an altered or removed entry, not a trail cut short at its end; it is unsigned, and approvals carry a name given by the caller.
- A resumed round can decide on a market that has moved; arena itself never replays a round cut after a model call.

## License

MIT
