"""The LLM seam of the graph, and the doubles that fill it (no network, no cost, no clock).

`LLM.invoke` is the only place a model is reached from the graph. Three implementations:

- `RecordedLLM`: replays the recorded stream of one round (parsed with arena's own `parse_stream`);
- `FakeLLM`: a scripted, deterministic model with injectable faults (timeouts, errors, malformed output, crashes);
- `OpenAICompatLLM`: a client for any OpenAI-compatible chat-completions endpoint (a local `llama-server`, vLLM,
  a hosted API), with a hard spending cap. Only `scripts/live_compare.py` builds it against a real endpoint.

`LLMRunner` turns any `LLM` into arena's `Runner` (the CLI runner seam of the hand-written council), so that
both implementations can be driven by the very same replies.
"""

from __future__ import annotations

import hashlib
import json
import os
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


def _json_text(text: str) -> Any:
    """The JSON value in a model's text. A fenced block is unwrapped; anything else that is not JSON raises ValueError."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        t = t.rsplit("```", 1)[0]
    return json.loads(t)


def is_loopback(base_url: str) -> bool:
    """True when the URL points at this machine (a local server costs nothing)."""
    import ipaddress
    from urllib.parse import urlparse

    host = (urlparse(base_url).hostname or "").lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_spending_setup(base_url: str, max_usd: float, price_in: float, price_out: float) -> None:
    """Raise ValueError for a spending cap that cannot work. The cap is checked against prices: with both at 0 every
    call is worth 0 and no cap, whatever its value, ever stops anything. A server outside this machine may bill, so
    it needs a cap and prices."""
    priced = price_in > 0 or price_out > 0
    if max_usd > 0 and not priced:
        raise ValueError("max_usd is set but both prices are 0: the cap would never trigger; give price_in and price_out")
    if not is_loopback(base_url) and not (max_usd > 0 and priced):
        raise ValueError(f"{base_url} is not on this machine and may bill: give max_usd and the prices (USD per million tokens)")


class OpenAICompatLLM:
    """A chat-completions client (`POST {base_url}/chat/completions`), structured output by JSON schema.

    - `models`: the model name per role, `{"member": ..., "president": ...}`.
    - the API key is read from the environment variable `api_key_env` (optional: a local server needs none).
    - `extra_body`: fields merged into every request, e.g. `{"chat_template_kwargs": {"reasoning_effort": "low"}}`
      for gpt-oss behind `llama-server --jinja`.
    - spending: `price_in_usd_per_mtok` / `price_out_usd_per_mtok` (0 for a local model). The cap `max_usd` is
      checked BEFORE each call against that call's worst case, then corrected with the real usage. It only works
      with prices: a cap with both prices at 0 is refused (`check_spending_setup` also refuses a remote URL without
      a cap and prices; `scripts/live_compare.py` calls it).
    - an empty `content` (a reasoning model that spent its whole budget thinking) is an empty answer: the reply
      carries an error and no structured output, which the council handles like any failed member.
    """

    def __init__(
        self, base_url: str, models: dict[str, str], *, max_usd: float = 0.0, price_in_usd_per_mtok: float = 0.0,
        price_out_usd_per_mtok: float = 0.0, api_key_env: str = "OPENAI_API_KEY", extra_body: dict[str, Any] | None = None,
        max_tokens: int = 4096, temperature: float | None = 0.0, seed: int | None = 0, structured: bool = True,
        client: Any = None,
    ) -> None:  # fmt: skip
        import httpx

        if max_usd > 0 and not (price_in_usd_per_mtok > 0 or price_out_usd_per_mtok > 0):
            raise ValueError("max_usd is set but both prices are 0: the cap would never trigger; give the prices")
        self.base_url = base_url.rstrip("/")
        self.models, self.max_usd, self.max_tokens = models, max_usd, max_tokens
        self.price_in, self.price_out = price_in_usd_per_mtok, price_out_usd_per_mtok
        self.extra_body, self.temperature, self.seed, self.structured = dict(extra_body or {}), temperature, seed, structured
        self.api_key_env = api_key_env
        self.client = client or httpx.Client()
        self.spent_usd = 0.0
        self._lock = threading.Lock()

    def _request(self, model: str, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model, "max_tokens": self.max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }  # fmt: skip
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.seed is not None:
            body["seed"] = self.seed
        if self.structured:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema, "strict": True}}
        return {**body, **self.extra_body}

    def invoke(self, role: str, system: str, user: str, schema: dict[str, Any], timeout_s: float) -> LLMReply:
        import httpx

        model = self.models["president" if role == "president" else "member"]
        worst = (len(system + user) / 3 * self.price_in + self.max_tokens * self.price_out) / 1e6  # 3 chars per token
        with self._lock:
            if self.spent_usd + worst > self.max_usd:
                raise BudgetExceeded(f"{self.spent_usd:.4f} USD spent, next call may cost {worst:.4f}, cap {self.max_usd}")
            self.spent_usd += worst  # reserved; corrected below with the real usage
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.api_key_env)
        if key:
            headers["Authorization"] = f"Bearer {key}"
        t0 = time.monotonic()

        def took() -> int:
            return int((time.monotonic() - t0) * 1000)

        def refund(real: float = 0.0) -> None:
            with self._lock:
                self.spent_usd += real - worst

        try:
            resp = self.client.post(f"{self.base_url}/chat/completions", json=self._request(model, system, user, schema),
                                    headers=headers, timeout=timeout_s)  # fmt: skip
        except httpx.TimeoutException:
            refund(worst)  # a timed-out call may have been billed: keep the reservation
            return LLMReply(error=f"timeout after {timeout_s} s", timed_out=True, latency_ms=took())
        except httpx.HTTPError as exc:
            refund()
            return LLMReply(error=f"transport error: {type(exc).__name__}: {str(exc)[:200]}", transport_failure=True, latency_ms=took())
        if resp.status_code >= 400:
            refund()
            return LLMReply(error=f"http {resp.status_code}: {resp.text[:200]}", latency_ms=took())
        try:
            data = resp.json()
            msg = data["choices"][0]["message"]
        except (ValueError, KeyError, IndexError, TypeError):
            refund()
            return LLMReply(error="malformed response", latency_ms=took())
        usage = data.get("usage") or {}
        n_in, n_out = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
        real = (n_in * self.price_in + n_out * self.price_out) / 1e6
        refund(real)
        text = msg.get("content")
        structured, error = None, None
        if not isinstance(text, str) or not text.strip():
            error = "empty answer: reasoning only, no content" if msg.get("reasoning_content") else "empty answer"
        else:
            try:
                structured = _json_text(text)
            except ValueError:
                error = "no structured output"
        if structured is None and error is None:
            error = "no structured output"
        return LLMReply(
            structured=structured, error=error, input_tokens=n_in, output_tokens=n_out, cost_uusd=int(real * 1e6),
            latency_ms=took(), model=data.get("model") or model,
        )  # fmt: skip
