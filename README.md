# council-graph-bench

Status: prototype. Nothing here is published, and no paid model call has ever been made by this repository.

A governance demonstrator for finance-style LLM workflows. It ports one real, small, hand-written LLM "veto council"
to LangGraph and compares the two implementations honestly, on the same recorded replies and on scripted faults.
It is **not** a claim that one implementation trades better, and the numbers below say nothing about trading.

## Context: the Trend Council of arena

arena is an open-source paper-trading project. Its Trend Council works like
this: a frozen trend-following engine gives a target position for six crypto perpetual contracts at each 4-hour bar
close. Three small-model members (a news watcher, a data controller, a risk advocate) each write an opinion; a
President reads them and may only lower each target (a coefficient of 1, 0.5 or 0). Deterministic code turns the
final targets into orders. Any failure of the council leaves the engine's targets untouched. The orchestration is
about 240 lines of hand-written Python (`TrendDecider`); the rules (parsing, merging brakes, planning orders) are
pure functions around it.

This repository keeps arena's pure functions **unchanged** (imported, never copied, from a read-only checkout) and
rewrites only the orchestration as a LangGraph state graph, so that the comparison measures the framework and not a
rewrite of the rules.

## Why LangGraph for a regulated workflow (the argument, not a result)

For a fintech, the interesting questions are rarely "does the model answer well" but:

- **Control**: where exactly may a model influence the outcome? Here: only through one node, whose output is parsed
  by arena's strict parser and can only lower a position. The graph makes that boundary a visible structure.
- **Audit**: what did each step see and decide, and can the record be altered afterwards? The graph writes a
  hash-chained trail per round.
- **Four eyes**: some actions need a second person. The graph can stop (`interrupt`) before adding exposure above a
  configured threshold and wait, for hours if needed, for a named approver, in another process.
- **Resilience**: a process that dies between two model calls should not pay for the calls again nor lose the round.

## The graph

```
START -> gate -> member x3 (parallel, Send) -> president -> resolve -> risk -> approval -> plan -> audit -> END
              \-------------------------------------------> resolve        (council not called)
```

| Node | What it does | Reuses from arena |
|---|---|---|
| gate | decides whether the council is called (nothing to brake, spot-cycle window, restoration) | rules re-expressed (3 conditions) |
| member x3 | one model call each, output parsed | `parse_proposals`, prompts, schema, message builder |
| president | reads the opinions, decides coefficients | `parse_president`, prompt, schema |
| resolve | merges brakes with those in force (a veto round can only lower) | `merge_brakes`, `brakes_from_payload` |
| risk | deterministic compliance: invariant "a brake never raises", arena's `max_position_bp` and `max_leverage_bp`; computes the exposure the round would add | `final_targets`, the policy loaded from arena's config |
| approval | `interrupt` when the exposure added is above `approval_threshold_bp`; a refusal or an unnamed approver means reduce-only | none (new) |
| plan | orders from final targets, validated by arena's order parser; justification text | `plan_actions`, `parse_decision`, `TrendDecider._justification` (text formatting only) |
| audit | hash chain over every step's facts, in a canonical order | none (new) |

State is checkpointed in SQLite after every step (`thread_id` = round id, synchronous writes).
The model sits behind a one-method seam (`LLM.invoke`); three implementations: recorded replies, a scripted fake with
fault injection, and a real provider client (never run here). The same double also drives the hand-written council
through arena's own `Runner` seam, so both implementations get exactly the same replies.

## Run

```
uv venv --python 3.12 .venv && uv pip install -p .venv/bin/python -r requirements.txt
export ARENA_PATH=~/dev/arena          # a checkout of arena, used read-only
export PYTHONDONTWRITEBYTECODE=1
PYTHONPATH=src .venv/bin/python -m pytest -q                      # about 3 minutes, no network (35 tests)
PYTHONPATH=src .venv/bin/python -m council_graph_bench.bench      # the free comparison, writes results/bench.json
PYTHONPATH=src .venv/bin/python -m council_graph_bench.regression # step 1: hand-written vs journal
```

arena is imported through `PYTHONPATH` only: nothing is installed in it and nothing is written under it.
A paid replay script exists (`scripts/paid_replay.py`, hard spending cap, refuses to run without an explicit flag and
a key); it has not been run and its numbers do not exist yet.

## Results (measured by `python -m council_graph_bench.bench`, raw output in `results/bench.json`)

Test inputs: the 102 recorded rounds of `council-perp:trend-1x` (2026-11-28 to 2026-12-07, frozen in `data/`) and
30 synthetic scenarios generated from a seed (`data/scenarios.json`), with brakes, malformed outputs, timeouts, a
failed member, a spot-cycle window, a held contract, a position flip and a policy breach. Models are recorded or
scripted: no model is called.

### Agreement of the decisions (graph vs hand-written, same replies)

| Inputs | Rounds | Identical on coefficients, final targets, orders, council behaviour, cost | Differences |
|---|---|---|---|
| Recorded rounds | 102 | 101 | 1: text of `president_error` on the round that was interrupted after its members (the CLI runner reports an OS error, the graph a generic crash message); decisions identical |
| Synthetic scenarios | 30 | 29 | 1, by design: S30, a target above arena's `max_position_bp`; the graph's risk node clamps it, the hand-written council does not |

Also checked against the journal: the graph's coefficients and final targets equal the journaled ones on the 101
rounds that have a decision, and the member message it builds hashes to the journaled `message_sha256` on every
round where the members were called (88 rounds x 3 members).
Rounds with a brake: 3 of 102 recorded (one event), 11 of 30 scenarios.

### Behaviour under failure (injected; the history has none)

Never an exception, in both implementations. Same outcome in both on: a member that times out, raises, returns an
error or no result (the others still count); a malformed member or President output (invalid items dropped alone,
an invalid President reply means "engine alone" in a bar round and "brakes in force kept" in a veto round); a
President timeout; every member down with a working President; a spot-cycle window too short (no model call at all).

### Orchestration overhead (models answer instantly, 115 rounds where the council was called, this machine)

| | median | p95 |
|---|---|---|
| hand-written `TrendDecider.decide` (writes its files to a temp dir) | 89.9 ms | 516.3 ms |
| graph, no checkpoint | 56.8 ms | 319.4 ms |
| graph, SQLite checkpoint after every step (synchronous) | 480.2 ms | 1453.5 ms |

This is not a like-for-like timing and does not show that the graph is faster: the hand-written figure includes
creating a temporary directory, writing `round.json` and arena's runner shim, which the graph does not do, and the
three variants run in the same order on each round (hand-written first). Read it as "same order of magnitude, and the
synchronous checkpoint is what costs".

A first run gave 65.6 / 52.1 / 391.8 ms medians on the same machine: the figures move by tens of percent between
runs, so only the orders of magnitude mean anything. The table is the latest run (`results/bench.json`).

Against a model call (measured in the journal by the study that preceded this repository: a full round takes about 12 s
of model time) the checkpointed graph adds a few percent; the figure is dominated by SQLite fsyncs on this disk and will
differ elsewhere. The synchronous mode is needed: with the default asynchronous checkpoint writes a SIGKILLed process
lost its checkpoint in our test and the members were called again.

### Lines of code (code lines only: no blank, comment or docstring; arena's shared pure functions counted in neither)

| | lines |
|---|---|
| hand-written `TrendDecider` class | 242 |
| graph: nodes with a hand-written equivalent (gate, members, president, resolve, plan, helpers) | 122 |
| graph: nodes with no hand-written equivalent (risk, approval, audit, chain, resume API) | 95 |
| `graph.py` in total (including state, wiring, imports) | 275 |

Fewer lines for the equivalent part, more lines overall for the added capabilities. This is a count, not a quality claim.

### What each implementation records (a 12-question checklist written for this bench)

The checklist is the author's, and five of its questions describe features the graph was built to add, so the 12/12
against 7/12 is a statement of scope, not a measurement of quality. Seven answers are looked up in real run artefacts;
the five graph-only "no" answers for the hand-written side and the graph's "can be resumed" answer are set as constants
in `bench.py` (the resume behaviour itself is tested in `tests/test_resume.py`).

Hand-written (decider result and journal fields): 7 of 12. Graph: 12 of 12. The five the hand-written version does not
answer: brakes in force before the round, policy checks run, human approval, a hash chain over the round's steps (arena's
journal chains events globally; the decider's own record is not chained), resumption from an intermediate state.
Per-question table in `results/bench.json` (`audit_coverage`).

### Resume and approval (separate OS processes, SQLite file shared)

Granularity of a resume: a step whose result was checkpointed is never run again. Killed during the parallel member
step, the members that had answered and been checkpointed are not called again (test with a 1.5 s delay: 2 members
done, 1 re-called, then the President) while one still in flight is called again (without the delay a second member
is re-called as well: the number of calls repeated depends on timing). A resume with a different snapshot than the
round started with is refused (`StaleInputs`), also when the round was parked at the approval.

| Experiment | Measured |
|---|---|
| process SIGKILLed when the President is about to be called | return code -9; 3 member calls had been made |
| next process on the same round | 1 model call (the President), 0 member calls; same decision as an uninterrupted round (4 calls) |
| round above the approval threshold | stops with the proposed exposure and brakes; the model calls (4) are already done |
| answer from another process: approve | 0 model calls; orders emitted; `approval` in the audit trail with the approver |
| answer: refuse, or approve without an approver name | 0 model calls; reduce-only (nothing may be added) |

## What this does not show

- Nothing about trading performance, or about the council's value: 84 of the 87 council decisions in the history were
  "no brake" and the 3 brakes come from one event (a jobs report). Agreement on history is therefore weak evidence.
- The 30 scenarios are invented by the author: they test what the author thought of, and the replies are scripted.
- Recorded replies prove the surrounding code is deterministic, not that a model would answer the same way again; no
  live model was run, so latency, cost and agreement under real model noise are **pending** (the paid script is written,
  capped, and not run).
- The recorded President message has no journaled hash; only the members' message is verified by hash.
- The exposure used for planning is the journaled one (an input), not recomputed from the account.
- The hand-written side is arena's production code, not rewritten; the graph reuses its pure functions and one text
  formatter (`_justification`). The graph is a re-expression, not an independent design.
- Resuming from a checkpoint changes a rule: arena never replays a round cut after a model call (to never pay twice).
  A resumed round may decide on a market that has moved; this repository does not implement a maximum age for a resume.
- The hand-written resume rule is arena's documented behaviour; it was not exercised here.
- The "risk" node's checks are simple comparisons with arena's own limits; they are not a compliance framework.
- The audit trail's hash chain detects an altered or removed entry in the middle or at the start, but not a trail cut
  short at its end (nothing anchors its last hash); it is not signed and not linked to arena's journal; approvals carry a name given by the caller, not an
  authenticated identity, and no timestamp.
- The real-provider client (`OpenAICompatLLM`) is untested against the live API.
- One portfolio, nine days, one author: no statistical power.

## Layout

`data/` frozen corpus and scenarios - `src/council_graph_bench/` (`graph.py` the graph, `llm.py` the model seam and
doubles, `outcome.py` normalised results, `scenarios.py`, `bench.py`, `resume_demo.py`, and step 1: `handwritten.py`,
`recorded.py`, `regression.py`, `corpus.py`) - `tests/` - `scripts/` - `results/`.
