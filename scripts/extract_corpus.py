"""Freeze the journaled rounds of one council portfolio into data/ (read-only on the source).

Usage: python scripts/extract_corpus.py <arena checkout> [--portfolio council-perp:trend-1x]

Reads <arena>/var-perp/journal/events.jsonl (a hash chain that is still being appended to: a partial last
line is ignored) and <arena>/var-perp/rounds/<round>/<portfolio dir>/. Nothing is written under <arena>.

That directory is the runtime state of a private deployment and is not published: the script is for the owner of
that journal, and cannot be run from public sources. Everything it writes is scrubbed on the way out (model names
made generic; runner-local identifiers dropped from the member streams) and checked against `DENYLIST`: it stops
with an error rather than write a file that matches.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

KEEP = {"round_data", "trend_engine_target", "agent_decision", "perp_fill", "council_opinion", "tool_call", "perp_llm_skipped"}
MEMBERS = ("news_watcher", "controller", "risk_advocate", "president")


# what must not be in the frozen corpus: runner-local paths and identifiers (the model names come from arena: see below)
DENYLIST = re.compile(r"/run/user|/home/|/tmp/|session_id|messaging_socket_path")
RUNNER_KEYS = ("session_id", "cwd", "original_cwd", "messaging_socket_path")  # of a stream event; no parser reads them


def model_names(arena: Path) -> tuple[str, str]:
    """(the members' model, the President's model) as arena names them, to be replaced by generic names."""
    sys.path.insert(0, str(arena))
    from arena.perp.council import MEMBERS_MODEL, PRESIDENT_MODELS

    return MEMBERS_MODEL, next(m for m in PRESIDENT_MODELS if m != MEMBERS_MODEL)


def rename_models(data: bytes, names: tuple[str, str]) -> bytes:
    return data.replace(names[0].encode(), b"member-model").replace(names[1].encode(), b"president-model")


def scrub_stream(data: bytes, names: tuple[str, str] | None = None) -> bytes:
    """A member's stream without the model names (when `names` is given) and the runner-local keys of each event.
    The other bytes of every line are kept as they were (compact JSON, no ASCII escapes)."""
    text = (rename_models(data, names) if names else data).decode("utf-8")
    lines = []
    for line in text.splitlines():
        ev = json.loads(line)
        for k in RUNNER_KEYS:
            ev.pop(k, None)
        lines.append(json.dumps(ev, separators=(",", ":"), ensure_ascii=False))
    return ("\n".join(lines) + ("\n" if text.endswith("\n") else "")).encode("utf-8")


def scrub_config(text: str) -> str:
    """The council config with generic model names (arena's own loader needs its names back: see handwritten.py)."""
    text = re.sub(r'(?m)^(model\s*=\s*)"[^"]*"', r'\1"member-model"', text)
    return re.sub(r'(?m)^(president_model\s*=\s*)"[^"]*"', r'\1"president-model"', text)


def check_clean(label: str, data: bytes, names: tuple[str, ...] = ()) -> None:
    """Stop the script rather than write a file that matches the denylist or still names a model."""
    text = data.decode("utf-8", "replace")
    hit = DENYLIST.search(text) or next((re.search(re.escape(n), text) for n in names if n in text), None)
    if hit:
        raise SystemExit(f"{label}: refusing to write, it matches the denylist ({hit.group()!r})")


def gz_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, compresslevel=9) as f:
        f.write(data)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("arena", type=Path)
    ap.add_argument("--portfolio", default="council-perp:trend-1x")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "data")
    a = ap.parse_args()
    var = a.arena / "var-perp"
    out: Path = a.out
    for stale in ("events.jsonl.gz", "rounds", "MANIFEST.json"):
        target = out / stale
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
    cfg = out / "config"
    cfg.mkdir(parents=True, exist_ok=True)
    names = model_names(a.arena)
    for name in ("perp-council-trend-1x.toml", "policy-perp-council-trend-1x.toml"):
        text = scrub_config((a.arena / "config" / name).read_text())
        check_clean(name, text.encode(), names)
        (cfg / name).write_text(text)
    kept: list[dict] = []
    last = None
    n_lines = 0
    with open(var / "journal" / "events.jsonl", "rb") as f:
        for raw in f:
            if not raw.endswith(b"\n"):
                break  # a line being written
            try:
                e = json.loads(raw)
            except json.JSONDecodeError:
                break
            n_lines += 1
            last = e
            if e["type"] in KEEP and e["payload"].get("portfolio") == a.portfolio:
                kept.append(e)
    body = rename_models("".join(json.dumps(e, separators=(",", ":")) + "\n" for e in kept).encode(), names)
    check_clean("events", body, names)
    gz_write(out / "events.jsonl.gz", body)
    rounds = [e for e in kept if e["type"] == "round_data"]
    manifest = {
        "source": "arena journal var-perp/journal/events.jsonl (MIT)",
        "portfolio": a.portfolio,
        "journal_lines_read": n_lines,
        "journal_end_seq": last["seq"],
        "journal_end_hash": last["hash"],
        "events_kept": len(kept),
        "events_sha256": hashlib.sha256(body).hexdigest(),
        "rounds": [],
    }
    for rd in rounds:
        p = rd["payload"]
        rid = p["round"]
        src = var / p["path"]
        dst = out / "rounds" / str(rid)
        rj = rename_models((src / "round.json").read_bytes(), names)
        check_clean(f"round {rid} round.json", rj, names)
        gz_write(dst / "round.json.gz", rj)
        have = []
        for m in MEMBERS:
            s = src / "members" / m / "stream.jsonl"
            if s.exists():
                stream = scrub_stream(s.read_bytes(), names)
                check_clean(f"round {rid} {m} stream", stream, names)
                gz_write(dst / "members" / f"{m}.stream.jsonl.gz", stream)
                have.append(m)
        manifest["rounds"].append({"round": rid, "seq": rd["seq"], "kind": p["kind"], "members": have,
                                   "round_json_sha256": hashlib.sha256(rj).hexdigest()})
    manifest["n_rounds"] = len(rounds)
    manifest["n_called"] = sum(1 for r in manifest["rounds"] if r["members"])
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(f"{len(rounds)} rounds, {manifest['n_called']} with a council call, {len(kept)} events, end seq {last['seq']}")


if __name__ == "__main__":
    main()
