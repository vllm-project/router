"""Reproduce the serial AgentX windows for the L4 Program scheduling tests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

SOURCE_SHA256 = "e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef"
TRACE_FILE = "agentx-l4-program.jsonl"
TRACE_SHA256 = "5d27fa3e91abf4749e56f91198c29c29c231e089a4ae70a5c87df561e06f1038"
TURNS = 8

# Zero-based (subagent group, first request). For each session, take the
# eligible window with the fewest output tokens, breaking ties by position.
# Keep the 16 cheapest sessions, breaking ties by ID, to bound CI decode time.
WINDOWS = {
    "7498029bdea4c18e5572e1e616fa9dff6068": (80, 10),
    "ecd3ea07309dd8a6b62b2f90fd8c60fa92b2": (5, 7),
    "89629bb87e4c39185e192ade167a8ff4092b": (2, 10),
    "748b75ff61b2e460c3a0da7db15be271afa0": (295, 4),
    "3e573575f7a9f0d647460e769c0a64e71d59": (25, 7),
    "002001296e8a8c38ad9d7cc436d691afc602": (49, 1),
    "4b433e21f63822412e0f27d5473da9ea1322": (1060, 3),
    "61c4d4d16f2ff84b31dc5970560c55d07dc7": (219, 3),
    "7cd243f492d78f2957b1f8d41e68a82b03bf": (22, 3),
    "f6186ae5ee058ff54beafb57cd5cd4a45bdc": (18, 1),
    "1499c406c828e8fe6b6af697e7799c6a715b": (3, 7),
    "94055207ca7ba1e62a4bdaf29652e35fdf14": (62, 9),
    "117ebe75819d050f308a0a81647893abd02d": (38, 0),
    "fc1b422d1b7a022e38072ff1e059e2eb718d": (47, 8),
    "da7f35eb92538719bc0ea317a0b25bb25162": (29, 3),
    "dee5c7d3983203a3c39d6a349527c39f65cb": (66, 1),
}


def _window(session: dict, group_index: int, start: int) -> dict:
    group = session["requests"][group_index]
    if (
        session["hash_id_scope"] != "local"
        or session["block_size"] != 64
        or group.get("type") != "subagent"
    ):
        raise ValueError(f"invalid AgentX subagent or hash layout in {session['id']}")
    calls = group["requests"][start : start + TURNS]
    if (
        len(calls) != TURNS
        or not 30_000 <= sum(q["in"] for q in calls) / TURNS <= 38_000
        or not all(
            q["model"] == calls[0]["model"]
            and q["in"] == 64 * len(q["hash_ids"])
            and q["in"] >= 24_576
            and q["out"] > 1
            and q["in"] + q["out"] <= 40_960
            for q in calls
        )
    ):
        raise ValueError(f"invalid AgentX request window in {session['id']}")
    # AgentInfer links each call to the latest completed predecessor. Reject
    # overlapping calls and any window that does not strictly grow its prefix.
    for previous, current in zip(calls, calls[1:]):
        prefix = previous["hash_ids"]
        gap = current["t"] - (previous["t"] + previous["api_time"])
        if not (
            0 <= gap <= 2
            and current["in"] > previous["in"]
            and current["hash_ids"][: len(prefix)] == prefix
        ):
            raise ValueError(f"invalid AgentX continuation in {session['id']}")
    return {**session, "requests": [{**group, "requests": calls}]}


def extract(source: Path) -> bytes:
    """Keep the original timing, output lengths and session-local hash IDs."""
    with source.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("upstream AgentX SHA-256 mismatch")
    selected = {}
    with source.open("rb") as handle:
        for line in handle:
            session = json.loads(line)
            if window := WINDOWS.get(session["id"]):
                selected[session["id"]] = _window(session, *window)
    if missing := WINDOWS.keys() - selected.keys():
        raise ValueError(f"missing AgentX sessions: {sorted(missing)}")
    body = "".join(
        json.dumps(selected[key], separators=(",", ":")) + "\n" for key in WINDOWS
    ).encode("utf-8")
    if hashlib.sha256(body).hexdigest() != TRACE_SHA256:
        raise ValueError("extracted AgentX SHA-256 mismatch")
    return body


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name(TRACE_FILE)
    )
    args = parser.parse_args()
    args.output.write_bytes(extract(args.source))
    print(f"Extracted {len(WINDOWS)} sessions: {TRACE_SHA256}")


if __name__ == "__main__":
    main()
