import asyncio
from contextlib import asynccontextmanager

import httpx
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from vllm_router import mini_lb
from vllm_router.router_args import RouterArgs

pytestmark = [pytest.mark.ready, pytest.mark.cpu]

SSE = b'data: {"text":"ok"}\n\ndata: [DONE]\n\n'


@asynccontextmanager
async def mini_client(monkeypatch, worker):
    app = web.Application()
    app.router.add_post("/{role}/v1/chat/completions", worker)
    # A cancelled handler lets the test observe the router closing its upstream connection.
    async with TestServer(app, handler_cancellation=True) as server:
        args = RouterArgs(
            policy="random",
            vllm_pd_disaggregation=True,
            prefill_urls=[(str(server.make_url("/prefill")), 8999)],
            decode_urls=[str(server.make_url("/decode"))],
        )
        monkeypatch.setattr(mini_lb, "lb", mini_lb.MiniLoadBalancer(args))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mini_lb.app), base_url="http://router"
        ) as client:
            yield client


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prefill_status", "decode_status", "logprobs", "expected"),
    [
        (200, 200, False, 200),
        (200, 200, True, 200),
        (200, 503, False, 503),
        (200, 429, True, 429),
        (502, 200, True, 502),
    ],
)
async def test_stream_propagates_worker_status(
    monkeypatch, prefill_status, decode_status, logprobs, expected
):
    async def worker(request):
        role = request.match_info["role"]
        status = prefill_status if role == "prefill" else decode_status
        if status != 200:
            return web.json_response(
                {"error": role}, status=status, headers={"Retry-After": "5"}
            )
        if logprobs:
            value = 1 if role == "prefill" else 2
            return web.Response(
                text=f'data: {{"meta_info":{{"input_token_logprobs":[{value}]}}}}\n\ndata: [DONE]\n\n',
                content_type="text/event-stream",
            )
        return web.Response(body=SSE, content_type="text/event-stream")

    async with mini_client(monkeypatch, worker) as client:
        response = await client.post(
            "/v1/chat/completions", json={"stream": True, "return_logprob": logprobs}
        )

    assert response.status_code == expected
    if expected == 200:
        assert response.headers["content-type"].startswith("text/event-stream")
        if logprobs:
            assert (
                response.content.splitlines()[0]
                == b'data: {"meta_info":{"input_token_logprobs":[1,2]}}'
            )
            assert response.content.endswith(b"data: [DONE]\n\n")
        else:
            assert response.content == SSE
    else:
        assert response.headers["retry-after"] == "5"
        assert response.headers["content-type"].startswith("application/json")
        assert response.json() == {
            "error": "prefill" if prefill_status != 200 else "decode"
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("error_role", ["prefill", "decode"])
async def test_stream_error_cancels_worker_waiting_for_headers(monkeypatch, error_role):
    waiting = asyncio.Event()
    disconnected = asyncio.Event()
    release = asyncio.Event()

    async def worker(request):
        if request.match_info["role"] == error_role:
            await waiting.wait()
            error = web.StreamResponse(
                status=429,
                headers={"Content-Type": "application/json", "Retry-After": "5"},
            )
            await error.prepare(request)
            # Closing the peer only after forwarding the entire error body would deadlock here.
            await disconnected.wait()
            await error.write_eof(b'{"error":"rate limited"}')
            return error
        waiting.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            disconnected.set()
            raise
        return web.Response(body=SSE)

    async with mini_client(monkeypatch, worker) as client:
        try:
            response = await asyncio.wait_for(
                client.post("/v1/chat/completions", json={"stream": True}), timeout=3
            )
            assert response.status_code == 429
            assert response.headers["content-type"].startswith("application/json")
            assert response.headers["retry-after"] == "5"
            assert response.json() == {"error": "rate limited"}
        finally:
            release.set()
