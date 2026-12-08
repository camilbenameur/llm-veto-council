"""The frozen corpus holds no vendor name and no runner-local identifier, and the extraction script cannot write one."""

from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("extract_corpus", ROOT / "scripts" / "extract_corpus.py")
extract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extract)


def committed_texts():
    for path in sorted((ROOT / "data").rglob("*")):
        if path.is_file():
            raw = path.read_bytes()
            yield str(path.relative_to(ROOT)), (gzip.decompress(raw) if path.suffix == ".gz" else raw).decode("utf-8")


def test_nothing_committed_under_data_matches_the_denylist_or_names_a_model():
    from arena.perp.council import MEMBERS_MODEL, PRESIDENT_MODELS

    seen = 0
    for name, text in committed_texts():
        hit = extract.DENYLIST.search(text)
        assert hit is None, f"{name}: {hit.group()!r}"
        for model in (MEMBERS_MODEL, *PRESIDENT_MODELS):
            assert model not in text, f"{name} names a model"
        seen += 1
    assert seen > 300  # the streams were really read


INIT = {"type": "system", "subtype": "init", "cwd": "/var/tmp/x", "session_id": "s-1", "original_cwd": "/var/tmp/x",
        "messaging_socket_path": "/run/user/1/x/9.sock", "model": "REAL-MEMBER", "tools": ["StructuredOutput"]}  # fmt: skip
RESULT = {"type": "result", "session_id": "s-1", "structured_output": {"résumé": "€ 5"}, "modelUsage": {"REAL-PRESIDENT": {}}}


def stream(*events):
    return ("\n".join(json.dumps(e, separators=(",", ":"), ensure_ascii=False) for e in events) + "\n").encode()


def test_the_scrub_drops_runner_keys_renames_models_and_keeps_the_rest_byte_for_byte():
    raw = stream(INIT, RESULT)
    out = extract.scrub_stream(raw, ("REAL-MEMBER", "REAL-PRESIDENT"))
    assert out == stream({"type": "system", "subtype": "init", "model": "member-model", "tools": ["StructuredOutput"]},
                         {"type": "result", "structured_output": {"résumé": "€ 5"}, "modelUsage": {"president-model": {}}})  # fmt: skip
    assert extract.scrub_stream(out) == out  # idempotent
    assert extract.DENYLIST.search(out.decode()) is None


def test_the_scrub_keeps_the_final_newline_as_it_was():
    assert not extract.scrub_stream(stream(RESULT).rstrip(b"\n")).endswith(b"\n")
    assert extract.scrub_stream(stream(RESULT)).endswith(b"\n")


def test_the_config_scrub_replaces_only_the_two_model_values():
    cfg = 'enabled = true\nmodel = "REAL-MEMBER"   # the three members\npresident_model = "REAL-PRESIDENT"\nname = "model"\n'
    assert extract.scrub_config(cfg) == (
        'enabled = true\nmodel = "member-model"   # the three members\npresident_model = "president-model"\nname = "model"\n')


def test_the_script_refuses_to_write_what_matches_the_denylist():
    for leak in (b'{"p": "/run/user/1000/x"}', b'{"session_id": "x"}', b"/home/someone/dir", b"/tmp/work"):
        with pytest.raises(SystemExit, match="denylist"):
            extract.check_clean("x", leak)
    with pytest.raises(SystemExit, match="denylist"):
        extract.check_clean("x", b'{"model": "REAL-MEMBER"}', ("REAL-MEMBER", "REAL-PRESIDENT"))
    extract.check_clean("x", b'{"model": "member-model"}', ("REAL-MEMBER", "REAL-PRESIDENT"))
