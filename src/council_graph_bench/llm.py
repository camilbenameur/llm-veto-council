"""The LLM seam of the graph, and the doubles that fill it (no network, no cost, no clock).

`LLM.invoke` is the only place a model is reached from the graph. Three implementations:

- `RecordedLLM`: replays the recorded stream of one round (parsed with arena's own `parse_stream`);
- `FakeLLM`: a scripted, deterministic model with injectable faults (timeouts, errors, malformed output, crashes);
- `OpenAICompatLLM`: the real provider client, with a hard spending cap. It is NOT used by any test or by the
  free bench; only `scripts/paid_replay.py` builds it.

`LLMRunner` turns any `LLM` into arena's `Runner` (the `cli -p` seam of the hand-written council), so that
both implementations can be driven by the very same replies.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from . import corpus


@dataclass
class LLMReply:
    structured: Any = None  # the structured output (None when there is none)
    error: str | None = None  # why there is none
    timed_out: bool = False
    transport_failure: bool = False  # no result event at all (the process died, the network dropped)
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_uusd: int = 0
    latency_ms: int = 0
    tool_calls: int = 0
    model: str | None = None
    stream_sha256: str | None = None


class LLM(Protocol):
    def invoke(self, role: str, system: str, user: str, schema: dict[str, Any], timeout_s: float) -> LLMReply: ...


def digest(obj: Any) -> str:
    """sha256 of a canonical JSON text (Decimals and other non-JSON values as strings)."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


# ---------------------------------------------------------------------------------------- recorded


class RecordedLLM:
    """The recorded reply of each role of one corpus round."""

    def __init__(self, round_id: int) -> None:
        self.round_id = round_id
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def invoke(self, role: str, system: str, user: str, schema: dict[str, Any], timeout_s: float) -> LLMReply:
        from arena.perp.agent import parse_stream

        with self._lock:
            self.calls.append(role)
        lines = corpus.member_stream(self.round_id, role)
        res = parse_stream(lines)
        return LLMReply(
            structured=res.decision, error=res.error, input_tokens=res.input_tokens,
            output_tokens=res.output_tokens, cache_read_tokens=res.cache_read_tokens,
            cache_write_tokens=res.cache_write_tokens, cost_uusd=res.cost_uusd, tool_calls=len(res.tool_calls),
            model=res.model_returned,
            stream_sha256=hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest(),
        )  # fmt: skip


# ---------------------------------------------------------------------------------------- scripted


@dataclass(frozen=True)
class Script:
    """What one role answers. kind: ok | timeout | error | no_result | raise. `structured` is the model's
    structured output for `ok` (which may be malformed on purpose). `latency_ms` is simulated, never slept."""

    kind: str = "ok"
    structured: Any = None
    message: str = ""
    latency_ms: int = 800
    cost_uusd: int = 1400
    input_tokens: int = 12
    output_tokens: int = 450

    def to_json(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}


NO_PROPOSAL = {"proposals": [], "resume": "nothing abnormal"}
NO_BRAKE = {"coefficients": [], "validity_h": 4, "justification": "No brake: the engine is followed."}


class FakeLLM:
    """Deterministic: the same script gives the same replies, in any order of calls (no clock, no randomness)."""

    def __init__(self, scripts: dict[str, Script] | None = None) -> None:
        self.scripts = scripts or {}
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def script(self, role: str) -> Script:
        default = Script("ok", NO_BRAKE if role == "president" else NO_PROPOSAL)
        return self.scripts.get(role, default)

    def invoke(self, role: str, system: str, user: str, schema: dict[str, Any], timeout_s: float) -> LLMReply:
        with self._lock:
            self.calls.append(role)
        s = self.script(role)
        if s.kind == "raise":
            raise RuntimeError(s.message or "injected failure")
        if s.kind == "timeout":
            return LLMReply(error=f"timeout after {timeout_s} s", timed_out=True, latency_ms=int(timeout_s * 1000))
        if s.kind == "no_result":
            return LLMReply(error="cli rc=1: no result event", transport_failure=True)
        if s.kind == "error":
            return LLMReply(
                error=f"result error_during_execution: {s.message[:200]}", latency_ms=s.latency_ms,
                cost_uusd=s.cost_uusd, input_tokens=s.input_tokens, output_tokens=s.output_tokens,
            )  # fmt: skip
        structured = json.loads(json.dumps(s.structured))
        reply = LLMReply(
            structured=structured, latency_ms=s.latency_ms, cost_uusd=s.cost_uusd,
            input_tokens=s.input_tokens, output_tokens=s.output_tokens, model="fake",
            stream_sha256=digest([role, user, s.structured]),
        )  # fmt: skip
        if structured is None:
            reply.error = "no structured output"
        return reply


class CallLog:
    """Wraps an LLM and appends the role of every call to a file (survives the death of the process)."""

    def __init__(self, inner: LLM, path: Path) -> None:
        self.inner, self.path = inner, path
        self._lock = threading.Lock()

    def invoke(self, role: str, system: str, user: str, schema: dict[str, Any], timeout_s: float) -> LLMReply:
        with self._lock, open(self.path, "a") as f:
            f.write(role + "\n")
            f.flush()
        return self.inner.invoke(role, system, user, schema, timeout_s)


# ---------------------------------------------------------------------------------------- arena Runner


def _result_event(reply: LLMReply) -> str:
    ev: dict[str, Any] = {
        "type": "result", "num_turns": 1,
        "usage": {
            "input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens,
            "cache_read_input_tokens": reply.cache_read_tokens,
            "cache_creation_input_tokens": reply.cache_write_tokens,
        },
        "total_cost_usd": reply.cost_uusd / 1_000_000,
        "modelUsage": {reply.model: {}} if reply.model else {},
    }  # fmt: skip
    if reply.structured is None and reply.error and reply.error.startswith("result error_during_execution: "):
        ev.update(subtype="error_during_execution", is_error=True, result=reply.error.removeprefix("result error_during_execution: "))
    else:
        ev.update(subtype="success", is_error=False, structured_output=reply.structured)
    return json.dumps(ev, default=float)  # Decimals of a recorded reply: parse_stream makes them Decimals again


class LLMRunner:
    """arena's `Runner` over an `LLM`: the hand-written council then talks to the same double as the graph."""

    def __init__(self, llm: LLM) -> None:
        self.llm = llm

    def __call__(self, cmd: list[str], stdin: str, env: dict[str, str], cwd: Path, timeout: float):
        from arena.perp.agent import TIMEOUT_RC

        from .recorded import role_of

        system = cmd[cmd.index("--system-prompt") + 1]
        schema = json.loads(cmd[cmd.index("--json-schema") + 1])
        reply = self.llm.invoke(role_of(cmd), system, stdin, schema, timeout)
        if reply.timed_out:
            return TIMEOUT_RC, [], ""
        if reply.transport_failure:
            return 1, [], "transport failure"
        return 0, [_result_event(reply)], ""


# ---------------------------------------------------------------------------------------- real provider


class BudgetExceeded(RuntimeError):
    pass


PRICES_USD_PER_MTOK = {  # (input, output); to be re-checked before any paid run
    "member": (0.10, 0.50),
    "alt": (2.0, 10.0),
    "president": (4.0, 20.0),
}


class OpenAICompatLLM:
    """The real provider, through the official SDK, structured output by JSON schema. NOT RUN by tests or the
    free bench. Spending is capped by `max_usd` on the worst-case estimate of each call, checked BEFORE it."""

    def __init__(self, models: dict[str, str], max_usd: float, max_tokens: int = 1200) -> None:
        import vendor  # imported lazily: nothing here is reached without an API key

        self.client = vendor.vendor()
        self.models, self.max_usd, self.max_tokens = models, max_usd, max_tokens
        self.spent_usd = 0.0
        self._lock = threading.Lock()

    def _price(self, model: str) -> tuple[float, float]:
        for k, v in PRICES_USD_PER_MTOK.items():
            if k in model:
                return v
        return max(PRICES_USD_PER_MTOK.values())  # unknown model: the dearest price

    def invoke(self, role: str, system: str, user: str, schema: dict[str, Any], timeout_s: float) -> LLMReply:
        model = self.models["president" if role == "president" else "member"]
        p_in, p_out = self._price(model)
        worst = (len(system + user) / 3 * p_in + self.max_tokens * p_out) / 1e6  # 3 chars per token: pessimistic
        with self._lock:
            if self.spent_usd + worst > self.max_usd:
                raise BudgetExceeded(f"{self.spent_usd:.4f} USD spent, next call may cost {worst:.4f}, cap {self.max_usd}")
            self.spent_usd += worst  # reserved; corrected below with the real usage
        t0 = time.monotonic()
        try:
            msg = self.client.messages.create(
                model=model, max_tokens=self.max_tokens, system=system, timeout=timeout_s,
                messages=[{"role": "user", "content": user}],
                output_config={"format": {"type": "json_schema", "schema": schema}},
            )  # fmt: skip
        except Exception as exc:  # noqa: BLE001 (any provider failure becomes a reply with an error)
            return LLMReply(error=f"provider error: {type(exc).__name__}: {str(exc)[:200]}",
                            timed_out="timeout" in type(exc).__name__.lower(),
                            latency_ms=int((time.monotonic() - t0) * 1000))  # fmt: skip
        u = msg.usage
        real = (u.input_tokens * p_in + u.output_tokens * p_out) / 1e6
        with self._lock:
            self.spent_usd += real - worst
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        try:
            structured, error = json.loads(text), None
        except ValueError:
            structured, error = None, "no structured output"
        return LLMReply(
            structured=structured, error=error, input_tokens=u.input_tokens, output_tokens=u.output_tokens,
            cost_uusd=int(real * 1e6), latency_ms=int((time.monotonic() - t0) * 1000), model=model,
        )  # fmt: skip
