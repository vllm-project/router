"""Adapt AgentInfer token-ID replay to Router Program scheduling, SMG and Dynamo."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path


class DynamoReplayClient:
    """Keep pretokenized prompts while dropping vLLM-only HTTP fields."""

    def __init__(self, client):
        self.client = client

    @staticmethod
    def body(values):
        return {
            key: value
            for key, value in values.items()
            if key not in ("add_special_tokens", "vllm_xargs")
        }

    async def post(self, url, *, json, headers):
        return await self.client.post(url, json=self.body(json), headers=headers)

    def stream(self, method, url, *, json, headers):
        return self.client.stream(method, url, json=self.body(json), headers=headers)

    async def get(self, *args, **kwargs):
        return await self.client.get(*args, **kwargs)

    async def aclose(self):
        await self.client.aclose()


def program_body(values, task, node, retention):
    """Keep AgentInfer's identities and release the actor on its last turn."""
    context = values["vllm_xargs"]["agentic_context"]
    if isinstance(context, str):
        context = json.loads(context)
    last = next(
        call
        for call in reversed(task.requests)
        if call.node_type == "request" and call.actor_id == node.actor_id
    )
    more = last.runtime_request_id != node.runtime_request_id
    context.update(
        expected_resume=more,
        expected_output_tokens=node.planned_output_tokens,
        kv_retention_ttl_seconds=retention if more else 0.0,
    )
    values["vllm_xargs"]["agentic_context"] = json.dumps(context)
    return values


def install() -> None:
    from agentinfer.agentbench.replay.prompt import TokenizerClient
    from agentinfer.agentbench.replay.transport import ReplayTransport
    from transformers import AutoTokenizer

    target = os.environ["ROUTER_AGENTX_TARGET"]
    retention = float(os.environ["ROUTER_PROGRAM_RETENTION"])
    context_limit = int(os.environ["ROUTER_REPLAY_CONTEXT_LIMIT"])
    out = Path(os.environ["ROUTER_REPLAY_OUT"])
    tokenizer = AutoTokenizer.from_pretrained(
        os.environ["ROUTER_REPLAY_MODEL"], local_files_only=True
    )
    original_init = ReplayTransport.__init__
    original_send = ReplayTransport.send
    original_body = ReplayTransport._body
    original_headers = ReplayTransport._headers
    completed_program_turns = {}

    async def text_token_ids(self, text):
        return tuple(tokenizer.encode(text, add_special_tokens=False))

    async def validate_context(self, plan, warmup_tokens):
        # Each serving engine has already reported this context limit.
        if warmup_tokens + 1 > context_limit:
            raise ValueError("TraceLab warmup exceeds engine context limit")
        for task in plan.tasks:
            for node in task.requests:
                if node.node_type == "request":
                    if (
                        node.planned_input_tokens + node.planned_output_tokens
                        > context_limit
                    ):
                        raise ValueError(
                            f"TraceLab request exceeds engine context limit: {node.source_key}"
                        )

    def headers(self, task, node):
        values = original_headers(self, task, node)
        program_id = f"{task.runtime_session_id}:{node.actor_id}"
        if target == "router":
            return values
        if target == "smg":
            values["x-smg-routing-key"] = program_id
            return values
        values["x-dynamo-session-id"] = program_id
        if node.parent_actor_id:
            values["x-dynamo-parent-session-id"] = (
                f"{task.runtime_session_id}:{node.parent_actor_id}"
            )
        return values

    def body(self, task, node, prompt):
        values = original_body(self, task, node, prompt)
        if target == "router":
            return program_body(values, task, node, retention)
        if target == "dynamo":
            values["nvext"] = {"agent_hints": {"osl": node.planned_output_tokens}}
        return values

    async def send(self, task, node, prompt):
        if prompt.token_ids is None:
            raise ValueError("AgentX replay requires token-ID prompts")
        result = await original_send(self, task, node, prompt)
        await release_dynamo_program(self, task, node, prompt, result)
        return result

    async def release_dynamo_program(self, task, node, prompt, result):
        if target != "dynamo" or not result.success:
            return
        key = (task.runtime_session_id, node.actor_id)
        completed = completed_program_turns.setdefault(key, set())
        completed.add(node.runtime_request_id)
        planned = {
            call.runtime_request_id
            for call in task.requests
            if call.node_type == "request" and call.actor_id == node.actor_id
        }
        if completed != planned:
            return
        # A distinct lifecycle request releases ThunderAgent's logical seats.
        # Dynamo 1.6 still dispatches this control request to its engine.
        # Keep it minimal and audit its usage outside the trace request facts.
        response = await self.client.post(
            f"{self.upstream}/v1/completions",
            headers=headers(self, task, node) | {"x-dynamo-session-final": "true"},
            json={
                "model": self.config.backend.model,
                "prompt": [prompt.token_ids[0]],
                "max_tokens": 1,
                "stream": False,
            },
        )
        response.raise_for_status()
        finished_at = datetime.now(timezone.utc).isoformat()
        usage = response.json().get("usage") or {}
        if usage.get("prompt_tokens") != 1 or usage.get("completion_tokens") not in (
            0,
            1,
        ):
            raise ValueError(f"Dynamo session-final exceeded its token budget: {usage}")
        with (out / "dynamo-session-final.jsonl").open("a") as output:
            output.write(
                json.dumps(
                    {
                        "program_id": ":".join(key),
                        "finished_at": finished_at,
                        "status": response.status_code,
                        "prompt_tokens": usage["prompt_tokens"],
                        "completion_tokens": usage["completion_tokens"],
                    }
                )
                + "\n"
            )

    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if target == "smg":
            from tests.python.e2e.perf.router_policy.competitors.smg_transport import (
                SMGReplayClient,
            )

            self.client = SMGReplayClient(self.client)
        elif target == "dynamo":
            self.client = DynamoReplayClient(self.client)

    ReplayTransport.__init__ = initialize
    TokenizerClient.text_token_ids = text_token_ids
    ReplayTransport.validate_tracelab_context = validate_context
    ReplayTransport._headers = headers
    ReplayTransport._body = body
    ReplayTransport.send = send
