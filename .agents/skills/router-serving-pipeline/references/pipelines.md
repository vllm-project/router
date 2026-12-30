# Router serving paths and checkpoints

Start at `src/server.rs` for route selection and validation, then follow
`src/routers/factory.rs` for the configured router or `src/routers/router_manager.rs`
when the request uses the inference gateway. The public HTTP API and the worker
transport are separate choices.

| Path | Where to trace | Boundary to prove |
| --- | --- | --- |
| Colocated HTTP | `src/routers/http/router.rs` and `src/routers/header_utils.rs` | Check the selected worker, the forwarded request and headers, and how the Router delivers backend status and body. Routing-time tokenization, when used for placement, is separate from model execution. Follow worker load through response EOF or body drop. |
| Colocated gRPC | `src/routers/http/router.rs`, `src/backend/frontend.rs`, `src/backend/convert.rs`, `src/backend/grpc.rs`, and `src/backend/openai.rs` | Follow prompt preparation and model/tokenizer selection into the RPC, then proto output back to the public JSON or SSE. Check supported request shapes, stop and finish handling, usage, and cancellation of the producer when an unfinished body is dropped. |
| Prefill/decode (P/D) | `src/routers/http/vllm_pd_router.rs`, `src/routers/http/pd_router.rs`, and `src/routers/http/pd_types.rs` | Follow admission, worker/rank binding and reservations into both legs. In sequential mode verify the selected decode receives the required KV metadata from prefill. For overlapping push paths, check either leg failing while its sibling is active. Follow the release owner through decode body completion or drop and, for gRPC P/D, the engine request ID used for `Control.Abort`. |
| Encoder + PD or E/P/D | `src/routers/http/epd.rs`, `src/routers/http/router.rs`, and `src/routers/http/vllm_pd_router.rs` | On the supported HTTP paths, check which P or combined PD worker consumes the encoder transfer. Preserve media position and identity; the Router forwards metadata and handles. In split E/P/D, verify that decode gets its KV handoff and does not receive encoder handles owned by prefill. Check text-only and existing-embedding bypasses. |

Check the pinned [gRPC capability boundaries](../../../../docs/backend/grpc.md#capability-boundaries),
[gRPC P/D contract](../../../../docs/backend/grpc.md#pd-disaggregation), and
[E/P/D scope](../../../../docs/epd.md#scope) to determine which cases can be compared.
For identity changes, distinguish correlation in `src/middleware.rs`, placement
identity in `src/request_identity.rs`, and the keys used by the worker or transfer.
If discovery changes, inspect `src/routers/http/vllm_service_discovery.rs` and test
the relevant membership or replacement transition. Treat a successful health probe
as readiness evidence for that probe and verify generation with a request.

## Choose a fixture that reaches the boundary

Use `cargo test --features cpu,ready --test <target>` with the target that
exercises the changed path. Select a focused case when diagnosing a failure.

| Target | Evidence it can provide |
| --- | --- |
| `streaming_tests` | HTTP stream framing, error propagation and timeout behavior through mock workers. |
| `grpc_vs_http_e2e`, `grpc_completion_frontend` | HTTP/gRPC request and response contracts on supported cases, or completion lowering and tokenization with the local frontend fixture. |
| `test_pd_routing`, `grpc_pd_routing` | HTTP or gRPC P/D dispatch, connector metadata, failure and cancellation with worker fixtures. |
| `grpc_epd_routing` | gRPC E+PD and E/P/D media handoff, raw fallback, and EC push cancellation with worker fixtures. |
| `test_epd_failure_timing` | E/P/D behavior on each side of a controlled handoff, including client drop through colocated PD, sequential P/D, and concurrent push paths. |

For a handoff race, test before and after ownership moves. The pre-handoff case
should show which dispatch can still be prevented and which active work is
cancelled. The post-handoff case should show that the live consumer is cleaned
up through the correct owner and the Router stops issuing EC cancellation after
ownership moves.
Use the `client_drop_races_the_handoff` cases in `test_epd_failure_timing` as
examples. Match the handoff checkpoint to the route before asserting ownership.

## Compare public output against a reference

For a response-parity change, compare against a known working route or the
direct worker API when it supports the same contract. Pin model, tokenizer,
request, and sampling settings. Check status, response structure, output order,
finish reason, and usage. For streams, inspect event order and termination as
well as assembled output. Compare generated text exactly only when the setup
supports determinism; otherwise state the invariant or task check used to judge
parity. Keep representative requests and client-visible results with the test
evidence.

For physical EC or KV transfer and generated-output claims, use real workers
with the matching backend version, connector, and topology. Read the
[P/D E2E guide](../../../../tests/python/e2e/pd_disagg_vllm/README.md) for existing
worker-backed P/D cases and the [E/P/D setup](../../../../docs/epd.md) for encoder
handoff requirements. A mock proves which payloads or control calls the Router
sent, so state that coverage separately from worker transfer or output parity.
