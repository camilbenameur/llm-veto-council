"""The OpenAI-compatible client, against an in-process transport: nothing here reaches a network."""

from __future__ import annotations

import json

import httpx
import pytest

from llm_veto_council import llm as llmmod

SCHEMA = {"type": "object", "properties": {"x": {"type": "integer"}}}


def client_for(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def answer(content, usage=(10, 5), **message) -> httpx.Response:
    return httpx.Response(200, json={
        "model": "served-model", "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]},
        "choices": [{"message": {"role": "assistant", "content": content, **message}}],
    })  # fmt: skip


def make(handler, **kw) -> llmmod.OpenAICompatLLM:
    kw.setdefault("models", {"member": "m", "president": "p"})
    return llmmod.OpenAICompatLLM("http://server/v1/", client=client_for(handler), **kw)


def test_request_shape_roles_and_extra_body(monkeypatch):
    seen = []
    monkeypatch.setenv("MY_KEY", "secret")

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((str(req.url), req.headers.get("authorization"), json.loads(req.content)))
        return answer('{"x": 1}')

    p = make(handler, api_key_env="MY_KEY", extra_body={"chat_template_kwargs": {"reasoning_effort": "low"}}, seed=7)
    r = p.invoke("president", "sys", "usr", SCHEMA, 5.0)
    p.invoke("controller", "sys", "usr", SCHEMA, 5.0)
    assert r.structured == {"x": 1} and r.error is None and (r.input_tokens, r.output_tokens) == (10, 5)
    assert r.model == "served-model"
    url, auth, body = seen[0]
    assert url == "http://server/v1/chat/completions" and auth == "Bearer secret"
    assert body["model"] == "p" and seen[1][2]["model"] == "m"
    assert body["temperature"] == 0.0 and body["seed"] == 7
    assert body["chat_template_kwargs"] == {"reasoning_effort": "low"}
    assert body["response_format"]["json_schema"]["schema"] == SCHEMA
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


def test_no_key_needed_for_a_local_server(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    auth = []
    p = make(lambda req: (auth.append(req.headers.get("authorization")), answer("{}"))[1])
    assert p.invoke("controller", "s", "u", SCHEMA, 5.0).structured == {}
    assert auth == [None]


def test_fenced_json_is_unwrapped():
    p = make(lambda req: answer('```json\n{"x": 2}\n```'))
    assert p.invoke("controller", "s", "u", SCHEMA, 5.0).structured == {"x": 2}


@pytest.mark.parametrize("message", [{}, {"reasoning_content": "thinking..."}])
def test_empty_content_is_an_empty_answer(message):
    p = make(lambda req: answer("", **message))
    r = p.invoke("controller", "s", "u", SCHEMA, 5.0)
    assert r.structured is None and r.error.startswith("empty answer") and not r.timed_out
    assert ("reasoning" in r.error) == bool(message)


def test_content_that_is_not_json_has_no_structured_output():
    r = make(lambda req: answer("sorry")).invoke("controller", "s", "u", SCHEMA, 5.0)
    assert r.structured is None and r.error == "no structured output"


def test_failures_become_replies_not_exceptions():
    def boom(req):
        raise httpx.ReadTimeout("slow")

    def down(req):
        raise httpx.ConnectError("refused")

    assert make(boom).invoke("controller", "s", "u", SCHEMA, 5.0).timed_out
    assert make(down).invoke("controller", "s", "u", SCHEMA, 5.0).transport_failure
    r = make(lambda req: httpx.Response(500, text="oops")).invoke("controller", "s", "u", SCHEMA, 5.0)
    assert r.structured is None and r.error.startswith("http 500")
    assert make(lambda req: httpx.Response(200, json={"nope": 1})).invoke("controller", "s", "u", SCHEMA, 5.0).error == "malformed response"


def test_the_spending_cap_is_checked_before_the_call():
    called = []
    p = make(lambda req: (called.append(1), answer("{}"))[1], max_usd=0.0001, price_in_usd_per_mtok=5.0, price_out_usd_per_mtok=20.0)
    with pytest.raises(llmmod.BudgetExceeded):
        p.invoke("controller", "s" * 30000, "u", SCHEMA, 10.0)
    assert called == [] and p.spent_usd == 0.0


def test_spending_is_corrected_with_the_real_usage():
    p = make(lambda req: answer("{}", usage=(1000, 100)), max_usd=1.0, price_in_usd_per_mtok=2.0, price_out_usd_per_mtok=10.0)
    r = p.invoke("controller", "s", "u", SCHEMA, 10.0)
    assert p.spent_usd == pytest.approx(0.003) and r.cost_uusd == 3000


def test_a_local_model_costs_nothing_with_the_default_cap():
    p = make(lambda req: answer("{}", usage=(100000, 1000)))
    p.invoke("controller", "s" * 100000, "u", SCHEMA, 10.0)
    assert p.spent_usd == 0.0


def test_a_cap_without_prices_is_refused_because_it_could_never_trigger():
    with pytest.raises(ValueError, match="never trigger"):
        make(lambda req: answer("{}"), max_usd=5.0)
    make(lambda req: answer("{}"), max_usd=5.0, price_in_usd_per_mtok=1.0)  # one price is enough to count tokens


@pytest.mark.parametrize("url, loopback", [
    ("http://127.0.0.1:18080/v1", True), ("http://localhost:8000/v1", True), ("http://[::1]:8000/v1", True),
    ("https://api.example.com/v1", False), ("http://10.0.0.5/v1", False), ("http://localhost.evil.example/v1", False),
])  # fmt: skip
def test_loopback_urls(url, loopback):
    assert llmmod.is_loopback(url) is loopback


@pytest.mark.parametrize("url, cap, p_in, p_out, ok", [
    ("http://127.0.0.1:1/v1", 0.0, 0.0, 0.0, True),  # a local server costs nothing
    ("http://127.0.0.1:1/v1", 5.0, 0.0, 0.0, False),  # a cap that cannot trigger
    ("http://127.0.0.1:1/v1", 5.0, 1.0, 2.0, True),
    ("https://api.example.com/v1", 0.0, 0.0, 0.0, False),  # a hosted endpoint with no limit at all
    ("https://api.example.com/v1", 5.0, 0.0, 0.0, False),
    ("https://api.example.com/v1", 0.0, 1.0, 2.0, False),  # prices without a cap
    ("https://api.example.com/v1", 5.0, 1.0, 2.0, True),
])  # fmt: skip
def test_the_spending_setup_check(url, cap, p_in, p_out, ok):
    if ok:
        llmmod.check_spending_setup(url, cap, p_in, p_out)
    else:
        with pytest.raises(ValueError):
            llmmod.check_spending_setup(url, cap, p_in, p_out)
