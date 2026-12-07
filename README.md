# council-graph-bench

Status: prototype, work in progress. Step 1 of 4 is done (frozen corpus and non-regression of the hand-written
implementation). The LangGraph port and the comparison are not written yet.

## What this is

A governance demonstrator for finance-style LLM workflows. It takes one real, small, hand-written LLM
"veto council" (the Trend Council of the open-source `arena` paper-trading project: three small-model members and a
President that may only lower position sizes, while deterministic code executes) and will port it to LangGraph, then
compare the two implementations honestly: same recorded model replies, same outputs, differences in explicitness,
approval gates, checkpoints/resume and audit trail. It is not a claim that one implementation trades better.

## What is in the repo now

- `data/`: a frozen corpus of 102 rounds of `council-perp:trend-1x` (2026-11-28 to 2026-12-07) extracted from the
  arena journal: `round.json` of each round, the recorded replies of every member and of the President, the journal
  events needed to rebuild each round's inputs, and the journal's end-of-chain seq/hash (`MANIFEST.json`).
  arena is MIT-licensed (same authors). About 5.7 MB.
- `scripts/extract_corpus.py`: how the corpus was made (read-only on the arena checkout).
- `src/council_graph_bench/recorded.py`: `RecordedRunner`, replays recorded replies through arena's own `Runner` seam.
- `src/council_graph_bench/handwritten.py`: runs arena's `TrendDecider` (imported unchanged) on a frozen round.
- `src/council_graph_bench/regression.py` and `tests/`: the non-regression check.

## Run

```
uv venv --python 3.12 .venv && uv pip install -p .venv/bin/python -r requirements.txt
export ARENA_PATH=~/dev/arena          # a checkout of arena, used read-only
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python -m council_graph_bench.regression
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest
```

arena is imported through `PYTHONPATH` only: nothing is installed in it and nothing is written under it. A full
replay takes about one minute. No model is called and no network is used.

## Measured results

Hand-written implementation replayed on the 102 frozen rounds (command above):

| Check | Result |
|---|---|
| `message_sha256` (first member message rebuilt from the journal) | 102 / 102 identical |
| Rounds with a journaled decision | 101 (one round, 1796601600, was interrupted after the members: no decision, no President reply) |
| `coefficients`, `final_bp`, `actions` | 101 / 101 identical |
| Whole parsed decision except the justification text | 101 / 101 identical |
| Justification text byte for byte | 47 / 101 (see below) |
| `council_called`, `council_off`, `president_ok` | 101 / 101 identical |

The justification text differs in 54 rounds only by the order in which the six contracts are listed: the journal
stores keys sorted, the live engine listed them in its own order. With the list sorted, 101 / 101 match.
LangGraph comparison results: pending.

## What this does not show

- Nothing here says anything about the performance of the trading strategy or of the council. 84 of the 87
  council decisions were "no brake"; the 3 brakes come from one event (a jobs report).
- The replay feeds recorded model replies. It shows that the surrounding code is deterministic and reproduced the
  journal, not that a model would answer the same way again.
- The exposure used when planning orders is the journaled one (an input), not recomputed from the account.
- The President's input message has no journaled hash: only the members' message is verified by hash.
- No real fault ever occurred in the journal (0 member failures, 0 President errors, 0 timeouts): behaviour under
  failure can only be tested with injected faults, in later steps.
- One portfolio, nine days, one author: no statistical power.
