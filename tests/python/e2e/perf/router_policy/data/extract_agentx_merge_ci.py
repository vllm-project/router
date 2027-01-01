"""Reproduce the 16-session AgentX slice for the L4 merged competitor comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

if __package__:
    from .extract_agentx_ci import SOURCE_SHA256
else:
    from extract_agentx_ci import SOURCE_SHA256

TRACE_FILE = "agentx-l4-pd-merge-c8.jsonl"
TRACE_SHA256 = "1b594542fe1a8a183b257deef366d7bf96b11eef6c05be613fd3d0989e1a4cfd"
# The start index of four contiguous direct requests in each source session.
# Keep extraction order fixed for the trace digest. AgentInfer shuffles sessions.
WINDOWS = {
    "3317a925c2a7f40e9eafe5f5532793a23c67": 11,
    "68309c98b493f2ec4584da82f72709bc4f4e": 2,
    "5ed3de2b572d237576f034af300c1a1f65d3": 2,
    "7e370a371b3de565f62dd133bd9e496947ac": 8,
    "72d021d543c045e303c44b3c478f626cd21b": 0,
    "786fc2864e590a1a8f57c01636868c677919": 1,
    "9d20c96e47e16cb73b565cfc4d64e416c6ae": 4,
    "8b4fa919eeed70e24f88f378ad22b98d2d0d": 3,
    "cee6b94f31cc73d642e0aa58c95529429860": 1,
    "89629bb87e4c39185e192ade167a8ff4092b": 23,
    "979ae6377c88be0e93531cdb9632795b6a7a": 6,
    "35de830dbe1dbe90e6eaa36bc4814c7410ec": 1,
    "7876a142592adb1fa7263e9fb602cd0705ff": 0,
    "33c12a75f9b49c1983a8d4d1dacb21ff90fe": 4,
    "07dd40536557a1d6440a923557c3129dc929": 0,
    "d92c323a6f1e1bf63d1ae4e5f0b2c8708580": 1,
}


def extract(source: Path) -> bytes:
    with source.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("upstream AgentX SHA-256 mismatch")
        handle.seek(0)
        selected = {}
        for line in handle:
            session = json.loads(line)
            session_id = session["id"]
            if session_id not in WINDOWS:
                continue
            start = WINDOWS[session_id]
            rows = session["requests"][start : start + 4]
            if len(rows) != 4 or any(row.get("type") == "subagent" for row in rows):
                raise ValueError(f"expected four direct requests in {session_id}")
            selected[session_id] = {**session, "requests": rows}
    if missing := WINDOWS.keys() - selected.keys():
        raise ValueError(f"missing AgentX sessions: {sorted(missing)}")
    body = "".join(json.dumps(selected[key]) + "\n" for key in WINDOWS).encode("utf-8")
    if hashlib.sha256(body).hexdigest() != TRACE_SHA256:
        raise ValueError("extracted AgentX SHA-256 mismatch")
    return body


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    body = extract(args.source)
    destination = args.output or Path(__file__).with_name(TRACE_FILE)
    destination.write_bytes(body)
    print(f"Extracted {len(WINDOWS)} sessions: {TRACE_SHA256}")


if __name__ == "__main__":
    main()
