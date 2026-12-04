"""Reproduce the eight-session AgentX slice for the L4 PD policy test."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

SOURCE_SHA256 = "e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef"
TRACE_FILE = "agentx-l4-pd-waves-8x3.jsonl"
TRACE_SHA256 = "f0899dd03d1771e48fa7cccd8e74b843b95262e1d04ecc58afb70bdbe2854335"
MAX_MODEL_LEN = 65536
# Zero-based (record index, subagent request indices). None retains a direct call.
WINDOWS = {
    "3e573575f7a9f0d647460e769c0a64e71d59": ((25, (30,)), (26, (22,)), (27, (1,))),
    "94055207ca7ba1e62a4bdaf29652e35fdf14": ((84, None), (85, None), (86, None)),
    "0ede42538334da8586bc60008762abfc0ab7": ((20, (11,)), (21, (12,)), (22, (10,))),
    "5ed3de2b572d237576f034af300c1a1f65d3": ((38, (12, 13, 14)),),
    "5b6e131844fbcb4a57f8cf516831dc679004": ((646, (17,)), (647, (13,)), (648, (20,))),
    "873df670bb4cc874c04b79732390b76504b7": ((67, None), (68, None), (69, None)),
    "0196085d85d2075a50b74cd8795ffbdcea9a": ((10, (2,)), (11, (0, 1))),
    "c7f957fd16feff9c2426ddb164994f410ebb": ((9, (1, 11, 43)),),
}


def _select_groups(session, window):
    groups = []
    block = session["block_size"]
    if session["hash_id_scope"] != "local" or block <= 0:
        raise ValueError(f"invalid AgentX hash layout for {session['id']}")
    for group_index, request_indices in window:
        group = session["requests"][group_index]
        if (group.get("type") == "subagent") != (request_indices is not None):
            raise ValueError(f"invalid selected group {group_index} in {session['id']}")
        if request_indices is None:
            requests = [group]
        else:
            requests = [group["requests"][index] for index in request_indices]
            group = {**group, "requests": requests}
        if not all(
            req.get("type") != "subagent"
            and req["in"] > 0
            and req["out"] > 1
            and req["in"] + req["out"] <= MAX_MODEL_LEN
            and len(req["hash_ids"]) == (req["in"] + block - 1) // block
            for req in requests
        ):
            raise ValueError(f"invalid selected group {group_index} in {session['id']}")
        groups.append(group)
    return groups


def extract(source: Path) -> bytes:
    """Keep three original calls per session in four heavy/light pairs."""
    with source.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("upstream AgentX SHA-256 mismatch")
    selected = {}
    with source.open("rb") as handle:
        for line in handle:
            session = json.loads(line)
            session_id = session["id"]
            if window := WINDOWS.get(session_id):
                selected[session_id] = {
                    **session,
                    "requests": _select_groups(session, window),
                }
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
    destination = args.output or Path(__file__).resolve().parent / TRACE_FILE
    destination.write_bytes(body)
    print(f"Extracted {len(WINDOWS)} sessions: {TRACE_SHA256}")


if __name__ == "__main__":
    main()
