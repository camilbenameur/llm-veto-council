"""Freeze the journaled rounds of one council portfolio into data/ (read-only on the source).

Usage: python scripts/extract_corpus.py <arena checkout> [--portfolio council-perp:trend-1x]

Reads <arena>/var-perp/journal/events.jsonl (a hash chain that is still being appended to: a partial last
line is ignored) and <arena>/var-perp/rounds/<round>/<portfolio dir>/. Nothing is written under <arena>.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path

KEEP = {"round_data", "trend_engine_target", "agent_decision", "perp_fill", "council_opinion", "tool_call", "perp_llm_skipped"}
MEMBERS = ("news_watcher", "controller", "risk_advocate", "president")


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
    for name in ("perp-council-trend-1x.toml", "policy-perp-council-trend-1x.toml"):
        shutil.copy(a.arena / "config" / name, cfg / name)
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
    body = "".join(json.dumps(e, separators=(",", ":")) + "\n" for e in kept).encode()
    gz_write(out / "events.jsonl.gz", body)
    rounds = [e for e in kept if e["type"] == "round_data"]
    manifest = {
        "source": "arena journal var-perp/journal/events.jsonl (MIT, same authors)",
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
        rj = (src / "round.json").read_bytes()
        gz_write(dst / "round.json.gz", rj)
        have = []
        for m in MEMBERS:
            s = src / "members" / m / "stream.jsonl"
            if s.exists():
                gz_write(dst / "members" / f"{m}.stream.jsonl.gz", s.read_bytes())
                have.append(m)
        manifest["rounds"].append({"round": rid, "seq": rd["seq"], "kind": p["kind"], "members": have,
                                   "round_json_sha256": hashlib.sha256(rj).hexdigest()})
    manifest["n_rounds"] = len(rounds)
    manifest["n_called"] = sum(1 for r in manifest["rounds"] if r["members"])
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(f"{len(rounds)} rounds, {manifest['n_called']} with a council call, {len(kept)} events, end seq {last['seq']}")


if __name__ == "__main__":
    main()
