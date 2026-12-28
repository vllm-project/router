"""Bind the Buildkite checkout to the live GitHub queue entry for Router."""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.request
from typing import Mapping

from changed_files import git

QUERY = """
query($number: Int!, $ref: String!) {
  repository(owner: "vllm-project", name: "router") {
    ref(qualifiedName: $ref) { target { oid } }
    pullRequest(number: $number) {
      baseRefName headRefOid state
      mergeQueueEntry { id enqueuedAt }
      labels(first: 100) { nodes { name } pageInfo { hasNextPage } }
      timelineItems(last: 100, itemTypes: [LABELED_EVENT, UNLABELED_EVENT]) {
        pageInfo { hasPreviousPage }
        nodes {
          ... on LabeledEvent { createdAt label { name } }
          ... on UnlabeledEvent { createdAt label { name } }
        }
      }
    }
  }
}
"""
LABELS = {"ready", "nightly-test"}


def lookup(number: int, branch: str) -> dict:
    token = os.environ.get("ROUTER_QUEUE_READ_TOKEN")
    if not token:
        raise SystemExit("Missing read-only queue credential")
    request = urllib.request.Request(
        "https://api.github.com/graphql",
        data=json.dumps(
            {
                "query": QUERY,
                "variables": {"number": number, "ref": f"refs/heads/{branch}"},
            }
        ).encode(),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        result = json.load(response)
    if result.get("errors"):
        raise SystemExit("GitHub could not verify queue metadata")
    return result["data"]["repository"]


def verify_checkout(env: Mapping[str, str]) -> None:
    if git("rev-parse", "HEAD") != env.get("BUILDKITE_COMMIT"):
        raise SystemExit("Unexpected queue checkout")


def admission(env: Mapping[str, str]) -> tuple[str, set[str]]:
    verify_checkout(env)
    branch = env["BUILDKITE_BRANCH"]
    base = env["BUILDKITE_MERGE_QUEUE_BASE_BRANCH"]
    match = re.fullmatch(
        rf"gh-readonly-queue/{re.escape(base)}/pr-([1-9][0-9]*)-[0-9a-f]+", branch
    )
    if not match or base != env["BUILDKITE_PIPELINE_DEFAULT_BRANCH"]:
        raise SystemExit("Unrecognized merge queue ref")
    number = int(match[1])
    repo = lookup(number, branch)
    pr = repo.get("pullRequest")
    if (
        not pr
        or pr["state"] != "OPEN"
        or pr["baseRefName"] != base
        or not pr.get("mergeQueueEntry")
        or not repo.get("ref")
        or repo["ref"]["target"]["oid"] != env["BUILDKITE_COMMIT"]
    ):
        raise SystemExit("Missing or obsolete merge group")
    head = pr["headRefOid"]
    # A live temporary ref alone does not prove it includes the current PR head.
    git("merge-base", "--is-ancestor", head, "HEAD")
    entry = pr["mergeQueueEntry"]
    labels = LABELS.intersection(label["name"] for label in pr["labels"]["nodes"])
    events = pr["timelineItems"]
    if not labels or pr["labels"]["pageInfo"]["hasNextPage"]:
        raise SystemExit("Cannot establish test labels. Label the PR and requeue.")
    if events["pageInfo"]["hasPreviousPage"] and (
        not events["nodes"] or events["nodes"][0]["createdAt"] >= entry["enqueuedAt"]
    ):
        raise SystemExit("Incomplete label history")
    for event in events["nodes"]:
        if (
            event["createdAt"] >= entry["enqueuedAt"]
            and event["label"]["name"] in LABELS
        ):
            raise SystemExit("Test labels changed after admission. Requeue the PR.")
    snapshot = f"{entry['id']}:{number}:{head}:{','.join(sorted(labels))}"
    print(f"Verified queue entry {snapshot}", flush=True)
    return snapshot, labels


if __name__ == "__main__":
    if admission(os.environ)[0] != os.environ["ROUTER_QUEUE_SNAPSHOT"]:
        sys.exit("Queue entry changed during testing. Requeue the PR.")
