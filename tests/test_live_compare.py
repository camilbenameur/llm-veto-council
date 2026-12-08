"""scripts/live_compare.py against an in-process fake chat-completions server: no model, no outside network."""

from __future__ import annotations

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("live_compare", ROOT / "scripts" / "live_compare.py")
live = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live)

MEMBER = {"proposals": [], "resume": "nothing abnormal"}
PRESIDENT = {"coefficients": [], "validity_h": 4, "justification": "No brake: the engine is followed."}


class Fake(BaseHTTPRequestHandler):
    bodies: list[dict] = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).bodies.append(body)
        president = "## Your role: the President" in body["messages"][0]["content"]
        if body["model"] == "mute":
            msg = {"role": "assistant", "content": "", "reasoning_content": "hmm"}
        else:
            msg = {"role": "assistant", "content": json.dumps(PRESIDENT if president else MEMBER)}
        out = json.dumps({"model": body["model"], "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                          "choices": [{"message": msg}]}).encode()  # fmt: skip
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


@pytest.fixture()
def server():
    Fake.bodies = []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


def test_the_plan_is_12_rounds_and_7_scenarios_and_dry_run_sends_nothing(server, capsys, tmp_path):
    assert live.main(["--base-url", server, "--model", "m", "--dry-run", "--out", str(tmp_path / "o.json")]) == 0
    text = capsys.readouterr().out
    assert text.startswith("19 items x 2 implementations = 136 model calls")
    assert text.count("corpus:") == 12 and text.count("scenario:") == 7
    assert Fake.bodies == [] and not (tmp_path / "o.json").exists()


def test_a_run_compares_both_implementations_on_one_endpoint_and_resumes(server, tmp_path):
    out = tmp_path / "live.json"
    args = ["--base-url", server, "--model", "m", "--president-model", "p", "--limit", "3", "--out", str(out),
            "--extra-body", '{"chat_template_kwargs": {"reasoning_effort": "low"}}']  # fmt: skip
    assert live.main(args) == 0
    doc = json.loads(out.read_text())
    assert len(doc["rows"]) == 3 and doc["summary"]["agree"] == doc["summary"]["same_brakes_and_targets"] == 3
    for r in doc["rows"]:
        assert r["handwritten"]["calls"] == r["graph"]["calls"] == 4 and r["graph"]["audit_chain_ok"]
        assert r["handwritten"]["input_tokens"] == r["graph"]["input_tokens"] == 400
    assert doc["summary"]["audit_questions_answered"] == {"handwritten": 7, "graph": 12}
    assert len(Fake.bodies) == 24
    assert {b["model"] for b in Fake.bodies} == {"m", "p"}
    assert all(b["temperature"] == 0.0 and b["seed"] == 0 and b["chat_template_kwargs"] == {"reasoning_effort": "low"} for b in Fake.bodies)
    assert "identical on **3 of 3**" in out.with_suffix(".md").read_text()
    assert live.main(args) == 0 and len(Fake.bodies) == 24  # everything done: nothing is sent again


def test_the_server_info_is_recorded_in_the_result_file(server, tmp_path):
    out = tmp_path / "live.json"
    info = "model.gguf sha256 ab12, Q4_K_M, llama-server b1234 --jinja -c 8192 --parallel 2"
    assert live.main(["--base-url", server, "--model", "m", "--limit", "1", "--server-info", info, "--out", str(out)]) == 0
    assert json.loads(out.read_text())["config"]["server_info"] == info
    other = ["--base-url", server, "--model", "m", "--limit", "1", "--server-info", "another build", "--out", str(out)]
    with pytest.raises(SystemExit):  # the run cannot silently go on with a different server
        live.main(other)
    live.main(["--base-url", server, "--model", "m", "--limit", "1", "--out", str(tmp_path / "plain.json")])
    assert "server_info" not in json.loads((tmp_path / "plain.json").read_text())["config"]


def test_an_existing_file_with_other_settings_is_refused(server, tmp_path):
    out = tmp_path / "live.json"
    live.main(["--base-url", server, "--model", "m", "--limit", "1", "--out", str(out)])
    with pytest.raises(SystemExit):
        live.main(["--base-url", server, "--model", "other", "--limit", "1", "--out", str(out)])


def test_empty_answers_are_counted_as_replies_without_a_usable_answer(server, tmp_path):
    out = tmp_path / "live.json"
    assert live.main(["--base-url", server, "--model", "mute", "--limit", "1", "--out", str(out)]) == 0
    row = json.loads(out.read_text())["rows"][0]
    assert row["handwritten"]["reply_errors"] and row["graph"]["reply_errors"]
    assert row["agree"]  # both fall back on the engine alone


def test_the_spending_cap_stops_the_run(server, tmp_path):
    out = tmp_path / "live.json"
    rc = live.main(["--base-url", server, "--model", "m", "--limit", "2", "--max-usd", "0.00001", "--price-in", "5",
                    "--price-out", "20", "--out", str(out)])  # fmt: skip
    assert rc == 1 and json.loads(out.read_text())["stopped"] and Fake.bodies == []


def test_a_cap_without_prices_stops_the_run_before_any_call(server, tmp_path):
    with pytest.raises(SystemExit, match="never trigger"):
        live.main(["--base-url", server, "--model", "m", "--limit", "1", "--max-usd", "5", "--out", str(tmp_path / "o.json")])
    assert Fake.bodies == [] and not (tmp_path / "o.json").exists()


def test_a_remote_endpoint_without_a_cap_and_prices_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="may bill"):
        live.main(["--base-url", "https://api.example.com/v1", "--model", "m", "--out", str(tmp_path / "o.json")])
    assert not (tmp_path / "o.json").exists()


@pytest.mark.parametrize("impl", ["handwritten", "graph"])
def test_a_control_run_repeats_one_implementation(server, tmp_path, impl):
    out = tmp_path / "control.json"
    args = ["--base-url", server, "--model", "m", "--limit", "2", "--control", impl, "--out", str(out)]
    assert live.main(args) == 0
    doc = json.loads(out.read_text())
    assert doc["config"]["control"] == impl and doc["summary"]["agree"] == 2
    for r in doc["rows"]:
        assert set(r) >= {impl, f"{impl}-repeat"} and "graph" not in set(r) - {impl, f"{impl}-repeat"}
        assert r[impl]["calls"] == r[f"{impl}-repeat"]["calls"] == 4
        assert ("audit_chain_ok" in r[impl]) == (impl == "graph")
    assert "audit_questions_answered" not in doc["summary"]
    assert len(Fake.bodies) == 16
    assert f"control run ({live.LABELS[impl]} twice)" in out.with_suffix(".md").read_text()
    with pytest.raises(SystemExit):  # a comparison does not resume a control file
        live.main(["--base-url", server, "--model", "m", "--limit", "2", "--out", str(out)])


def test_the_default_output_of_a_control_run_is_named_after_it(server, capsys):
    assert live.main(["--base-url", server, "--model", "m", "--control", "graph", "--dry-run"]) == 0
    text = capsys.readouterr().out
    assert text.startswith("19 items x 2 runs of the graph council = 136 model calls")
    assert str(Path("results") / "live-m-control-graph.json") in text and Fake.bodies == []


def test_a_different_reason_text_keeps_the_same_brakes():
    row = {"agree": False, "differences": ["coefficients"], "a": {"coefficients": {"X": "0.5"}}, "b": {"coefficients": {"X": "0.5"}}}
    assert live.same_brakes(row, "a", "b")
    assert not live.same_brakes({**row, "b": {"coefficients": {"X": "0"}}}, "a", "b")
    assert not live.same_brakes({**row, "differences": ["coefficients", "final_bp"]}, "a", "b")


def test_only_and_repeat_select_and_repeat_items(server, tmp_path):
    out = tmp_path / "rep.json"
    args = ["--base-url", server, "--model", "m", "--only", "scenario:S01-calm", "--repeat", "3", "--out", str(out)]
    assert live.main(args) == 0
    doc = json.loads(out.read_text())
    assert [r["case"] for r in doc["rows"]] == ["scenario:S01-calm#1", "scenario:S01-calm#2", "scenario:S01-calm#3"]
    assert len(Fake.bodies) == 3 * 2 * 4
    with pytest.raises(SystemExit):
        live.main(["--base-url", server, "--model", "m", "--only", "corpus:0", "--dry-run"])
