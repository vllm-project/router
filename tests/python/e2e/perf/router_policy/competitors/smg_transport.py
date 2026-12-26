"""Map exact token-ID replay to SMG 1.14's native /generate endpoint."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager

import httpx


def native_body(body: dict) -> dict:
    return {
        "model": body["model"],
        "input_ids": body["prompt"],
        "sampling_params": {
            "max_new_tokens": body["max_tokens"],
            "min_new_tokens": body["min_tokens"],
            "ignore_eos": body["ignore_eos"],
            "sampling_seed": body["seed"],
        },
        "stream": body.get("stream", False),
    }


def usage(meta: dict) -> dict:
    return {
        "prompt_tokens": meta["prompt_tokens"],
        "completion_tokens": meta["completion_tokens"],
    }


class GenerateStream:
    """Expose native SSE chunks to AgentInfer's streaming completion parser."""

    def __init__(self, response: httpx.Response):
        self.response = response
        self.status_code = response.status_code
        self.is_error = response.is_error

    async def aread(self):
        return await self.response.aread()

    async def aiter_lines(self):
        previous_text = ""
        finished = False
        async for line in self.response.aiter_lines():
            if not line.startswith("data:"):
                continue
            value = line[5:].strip()
            if value == "[DONE]":
                if not finished:
                    raise ValueError("SMG generation ended before final usage")
                yield line
                continue
            if not value:
                continue
            payload = json.loads(value)
            if payload.get("error") or payload.get("type") == "error":
                yield line
                continue
            text = payload["text"]
            if not text.startswith(previous_text):
                raise ValueError("SMG generated text is not cumulative")
            meta = payload["meta_info"]
            chunk = {"choices": [{"text": text[len(previous_text) :]}]}
            previous_text = text
            if meta.get("finish_reason") is not None:
                chunk["usage"] = usage(meta)
                finished = True
            yield "data: " + json.dumps(chunk)


class SMGReplayClient:
    """Translate only inference calls; preserve the original client and timings."""

    def __init__(self, client: httpx.AsyncClient):
        self.client = client

    @staticmethod
    def _url(url: str) -> str:
        if not url.endswith("/v1/completions"):
            raise ValueError(f"unexpected SMG replay endpoint {url}")
        return url.removesuffix("/v1/completions") + "/generate"

    async def post(self, url, *, json, headers):
        response = await self.client.post(
            self._url(url), json=native_body(json), headers=headers
        )
        if response.is_error:
            return response
        return httpx.Response(
            response.status_code,
            json={"usage": usage(response.json()["meta_info"])},
            request=response.request,
        )

    @asynccontextmanager
    async def stream(self, method, url, *, json, headers):
        async with self.client.stream(
            method, self._url(url), json=native_body(json), headers=headers
        ) as response:
            yield GenerateStream(response)

    async def aclose(self):
        await self.client.aclose()
