"""Reproduce the sixteen-session AgentX slice for the L4 PD policy test."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

SOURCE_SHA256 = "e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef"
TRACE_FILE = "agentx-l4-pd-decode-c8.jsonl"
TRACE_SHA256 = "4df595c9edd1f2842d1d7af08f86e4c65bb4eb8b069ee3a0fe5bacdd07af3e68"
MAX_MODEL_LEN = 65536
# Source sessions are ordered by their intended replay wave. Each entry lists
# zero-based (record index, subagent request indices). None retains a direct call.
WINDOWS = {
    "46350c0355fa3f1922abb20cf7f5724bd7cd": ((91, (34, 37)), (92, (33,))),
    "7faf6e11ec2769f1f15ea43625155f9547a8": ((164, (1, 9)),),
    "94055207ca7ba1e62a4bdaf29652e35fdf14": ((74, (8, 11)),),
    "578354185933aedcdc6c17fbfbfcfb48876b": ((14, (10, 18)),),
    "3e8b931fd474375ea08ae58872aea7a8e0f5": ((7, (5, 11)),),
    "5ed3de2b572d237576f034af300c1a1f65d3": ((16, (12, 25)),),
    "631738ac31321409f3a8de750fd5cd0ea334": ((135, (4, 6)),),
    "5cbd632dae8626a5743d4a3ce38bd74ff9dc": ((54, (7, 13)),),
    "5fc8495d01a2ad301e8ca7879579f2529029": ((18, (24, 27)), (20, (25,))),
    "212e46e294bd09113e425ebc8a430cc528a6": ((115, (2, 13)),),
    "f50cbb744582cdb59fe82ad9e1aed26fa696": ((68, (25, 34)),),
    "c7f957fd16feff9c2426ddb164994f410ebb": ((136, (1, 3)),),
    "65e68541af1a7d2427b660ff82d4e100583d": ((44, (7, 13)),),
    "f6186ae5ee058ff54beafb57cd5cd4a45bdc": ((18, (23, 25)),),
    "b3063a45c5abbf0de6a8c18698d6d66b602b": ((20, (17, 20)),),
    "957c75a1ea644fa66deeb8f9ca184612d3c0": ((13, (6, 18)),),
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
    """Keep the original calls from two eight-session waves."""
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
