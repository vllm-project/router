"""Reproduce the review's context-capped AgentX 6-session, 36-request slice."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

SOURCE_SHA256 = "e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef"
TRACE_FILE = "agentx-l4-6x6.jsonl"
TRACE_SHA256 = "2a56b5de298c07542d82026b85b5f3fdebc838df070c80d534802c9cec1e6bee"
MAX_MODEL_LEN = 65536
SESSION_COUNT = 6
TURNS_PER_SESSION = 6
CANDIDATE_TURNS = 12


def _calls(entries):
    for entry in entries:
        if entry.get("type") == "subagent":
            yield from _calls(entry["requests"])
        else:
            yield entry


def extract(source: Path) -> bytes:
    """Select each cohort's middle two sessions, then keep six original turns."""
    with source.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("upstream AgentX SHA-256 mismatch")
    eligible = []
    with source.open("rb") as handle:
        for line in handle:
            session = json.loads(line)
            turns = session["requests"][:CANDIDATE_TURNS]
            block = session["block_size"]
            if (
                len(turns) != CANDIDATE_TURNS
                or session["hash_id_scope"] != "local"
                or block <= 0
            ):
                continue
            requests = list(_calls(turns))
            if requests and all(
                req["in"] > 0
                and req["out"] > 1
                and req["in"] + req["out"] <= MAX_MODEL_LEN
                and len(req["hash_ids"]) == (req["in"] + block - 1) // block
                for req in requests
            ):
                eligible.append(
                    (
                        sum(req["in"] for req in requests),
                        session["id"],
                        {**session, "requests": turns},
                    )
                )
    eligible.sort(key=lambda item: (item[0], item[1]))
    if len(eligible) != 57:
        raise ValueError(f"expected 57 eligible source sessions, got {len(eligible)}")
    # Middle two of the old 5-8, 27-30, and 50-53 cohorts: ranks 6-7, 28-29, 51-52.
    selected = [
        {**item[2], "requests": item[2]["requests"][:TURNS_PER_SESSION]}
        for start in (5, 27, 50)
        for item in eligible[start : start + 2]
    ]
    body = "".join(json.dumps(session) + "\n" for session in selected).encode("utf-8")
    if hashlib.sha256(body).hexdigest() != TRACE_SHA256:
        raise ValueError("extracted AgentX SHA-256 mismatch")
    return body


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    body = extract(args.source)
    destination = args.output or Path(__file__).resolve().parent / TRACE_FILE
    destination.write_bytes(body)
    print(
        f"Extracted {SESSION_COUNT} sessions and "
        f"{SESSION_COUNT * TURNS_PER_SESSION} requests: {TRACE_SHA256}"
    )


if __name__ == "__main__":
    main()
