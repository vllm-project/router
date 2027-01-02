# Encoder + PD / E/P/D routing (experimental)

The native Rust router can orchestrate remote encoders before forwarding a chat
request to a combined prefill/decode worker or separate P and D workers. Embeddings move through vLLM's EC
connector. The router forwards the expanded prompt token ids and `PromptInfo.media`
(placeholder range, CPU-side kwargs, and hash) plus the connector handles.
No PyTorch dependency or tensor deserialization is needed in the router.

The `Prompt.Media` handoff below is the gRPC path. HTTP workers still use the
metadata rewrite described in [HTTP workers](#http-workers). Rust gRPC EPD
function and design landed at vLLM v0.36.0 with `PromptInfo.media`: the encoder
returns the handoff from `ResponseOptions.prompt_media`. That is the design
and the wire contract. A v0.30 frontend does not compile this path:
`PromptInfo` has no `media` field and `ResponseOptions` has no `prompt_media`.
Dropping those fields would send the raw pixels to PD, PD would preprocess
again, and that is the extra latency this handoff exists to remove.

v0.36.0 still pays a separate frontend cost on every raw `data:` image:
`validate_media_uri` runs `Url::parse` over the whole data URI only to read the
scheme ([vllm#76671](https://github.com/vllm-project/vllm/issues/76671)). That
parse is about 20 ms on a ~3 MB PNG and is paid once per request. It can make
current gRPC EPD look the same as, or a few milliseconds slower than, Python
HTTP, especially at c=1. The parse is in the worker's Rust frontend, not in the
router handoff. The cost is per request, not a one-shot startup fee: more
requests add more parse work, and concurrent requests can queue on the worker
CPU. The header-only check is merged
([vllm#76673](https://github.com/vllm-project/vllm/pull/76673)) with no
interface or design change, and is expected in v0.37. On v0.37 the same gRPC
EPD path should be faster, including at c=1, by at least that parse.

A v0.36 frontend talking to a v0.30 worker cannot complete multimodal EPD. An
older encoder has no `PromptInfo.media` to send, so every request would be
encoded and then sent raw, and the consumer would preprocess it again. An older
consumer cannot take the features. Text-only requests never call the encoder,
so they still work without `--epd-config`. PD needs the expanded token ranges
and the metadata-only kwargs, not only the EC cache.

`--epd-config` therefore refuses startup, and refuses a later `add_worker`,
`add_prefill_server`, or `add_decode_server`, when a gRPC encoder, PD, P, or D
reports an engine version older than 0.36.0, or an empty or unreadable
version. Start without `--epd-config` for text-only serving on an older
worker.

Plain gRPC P/D (no `--epd-config`) has a lower floor: workers older than
v0.30.0 still pass the health probe, but integer connector fields such as
ports reach the engine as floats, so decode finishes `abort` with no tokens.
The router warns on those versions. EPD needs 0.36 because of
`Prompt.Media`.

Workers speak the Rust `Inference` API on `--grpc-port`. On v0.36,
`vllm serve --grpc-port` is that same Inference server: Python starts
`vllm-rs` for you. `vllm-rs serve --grpc-port` is the same service started
directly. `vllm serve --grpc` is the Python SMG `VllmEngine` server and is a
different API; this router does not talk to it.

Configure E workers as EC producers and PD or P
workers as matching EC consumers, as for the vLLM encoder disaggregation example.
The example connector needs a shared filesystem; NIXL and Mooncake need their
usual backend dependencies and network connectivity. D is a KV consumer: it
receives the same featured prompt with `kv_transfer_params.do_remote_prefill`
and does not receive the EC handles.

```bash
cargo build --release --bin vllm-router
target/release/vllm-router \
  --host 0.0.0.0 --port 8000 \
  --worker-urls grpc://pd0:50051 grpc://pd1:50051 \
  --policy random \
  --epd-config '{
    "encoder_urls": ["grpc://e0:50051", "grpc://e1:50051"],
    "consumer_zmq_addrs": {
      "grpc://pd0:50051": "tcp://pd0:14579",
      "grpc://pd1:50051": "tcp://pd1:14579"
    }
  }'
```

`consumer_zmq_addrs` is for Mooncake PUSH and must map each configured PD
consumer URL (`grpc://` for this path) to that worker's configured EC control
address. For NIXL PULL or the shared-file example connector, omit this map.
A worker added at runtime must use the pool's transport, and a PD or P worker
that is not in a nonempty map is refused.
The PD worker is selected before encoding so the producer and the request use
the same destination. Media items are assigned to encoders round-robin; images
landing on the same encoder are batched into a single request, like the Python
EPD proxy.

Send ordinary OpenAI chat requests to `/v1/chat/completions`. Each raw media item
is sent to an encoder. When every item comes back with an expansion and kwargs,
the consumer receives those features and does not preprocess the media. vLLM
v0.36.0 rejects raw media mixed with features, so if any item cannot be featured the
whole request is sent raw and the consumer preprocesses every item. In E→P→D
with gRPC workers, that fallback runs P first and D receives the expanded prompt
and features P returns, so a language-model-only D never sees raw media. Repeated
images keep their original positions and independent transfer IDs. KV-aware
routing scores gRPC EPD prompts by token ids without the image hash, so it does
not credit cached blocks from the first image onward.
Sampling options pass through unchanged. On gRPC, request options the proto
cannot express are rejected with 400, including `image_embeds`. Text-only
inputs do not call the encoders. Mooncake consumers
with rank-qualified URLs reject caller-provided nonempty `ec_transfer_params`
with HTTP 400: those handles may belong to a different consumer. Send raw media
through the router instead. Unranked DP=1 and address-map-free NIXL/Example inputs
retain their existing behavior. gRPC EPD then goes through the typed handler.

When the encoder cannot feature every item, or reports that it could not keep an
embedding for the consumer to load (`unavailable`), gRPC EPD sends the raw media to
PD, or to P in E→P→D, so the consumer can preprocess. It omits
`ec_transfer_params` on that fallback and cancels the published pushes, so a
Mooncake consumer encodes locally instead of waiting for a transfer. HTTP EPD
still returns the encoder failure without submitting a partially prepared PD
request.

gRPC E+PD follows the router's retry settings (`--retry-max-retries`,
`--disable-retries`). A retryable worker failure before the response starts is
sent again. With Mooncake each attempt encodes again, because the push must go
to the worker chosen for that attempt. Without Mooncake the first encode is
reused. An encoder-stage error is not retried. gRPC E→P→D and HTTP EPD requests
are not replayed.

Abandoned Mooncake pushes receive best-effort cancellation over their existing
ZMQ control channel; backend expiration remains the fallback if cancellation
cannot reach the consumer. The consumer owns request completion/abort cleanup
after a successful PD response header over HTTP, or after PD's first generated
output over gRPC.

## Scope

- Native binary CLI and Python launcher both accept `--epd-config`.
- Regular E+PD or static vLLM E/P/D mode, including consumer DP>1, no IGW.
- gRPC E/P/D `--epd-config` cannot be combined with Program scheduling. Startup
  refuses it. gRPC E+PD and HTTP E/P/D still can. See
  [Program scheduling](#program-scheduling).
- Rust gRPC EPD with `Prompt.Media` needs vLLM 0.36.0 or later. `--epd-config`
  refuses startup, and later worker adds, when a gRPC encoder or consumer is
  older than that, or when the engine version is empty or unreadable.
  v0.36.0 is where this function and `PromptInfo.media` design landed.
  v0.37 is expected to include the data-URI header check, which removes the
  extra gRPC frontend parse without changing this interface.
- `grpc://` encoder, prefill, decode, and combined PD workers, or the HTTP
  workers in [HTTP workers](#http-workers). The client still speaks HTTP to
  the router.
- Encoder TP/PP constraints remain backend-specific and unchanged.
- Static E URLs; E health-aware routing and dynamic consumer discovery are not added.
  The service registry has no encoder role, and vLLM does not publish EC control
  addresses, so Mooncake PUSH cannot resolve a newly registered consumer. Dynamic
  discovery for NIXL PULL or the example connector is a smaller follow-up.
- Token-level handoff (`PromptInfo.media`). Request options the proto cannot
  express are rejected with 400: `image_url.detail` other than `auto`,
  `mm_processor_kwargs`, `video.num_frames`, and `media_io_kwargs` other than
  `video.fps`. `.npy` and `image_embeds` inputs stay rejected.
- No early metadata publication, encoder batching changes, or engine/scheduler changes.
- Image is the validated path. Video and audio have code paths and CPU tests on
  both transports. Validate them with your own model before relying on them.
- HTTP and gRPC share one encoder stage in `routers::http::epd` (assignment,
  request id, Mooncake consumer lookup, fan-out, EC transfer entries,
  `EpdHandoff`). Transport-specific work is in `epd/http.rs` and `epd/grpc.rs`.
  gRPC wire construction and status mapping live in `backend::encoder`.
  Media-part parsing is `protocols::media`. Encoder assignment is an
  `EncoderPolicy` trait (round-robin today). Making that policy configurable
  is a follow-up; it is not part of this change.

## HTTP workers

All-HTTP encoder and worker URLs are still accepted. That path rewrites each
media part to `image_embeds` / `video_embeds` / `audio_embeds` metadata and
forwards `ec_transfer_params`. It does not send `PromptInfo.media`, so the
v0.36.0 `Prompt.Media` gate does not apply to it.

```bash
target/release/vllm-router \
  --host 0.0.0.0 --port 8000 \
  --worker-urls http://pd0:8000 http://pd1:8000 \
  --policy random \
  --epd-config '{
    "encoder_urls": ["http://e0:8000", "http://e1:8000"],
    "consumer_zmq_addrs": {
      "http://pd0:8000": "tcp://pd0:14579",
      "http://pd1:8000": "tcp://pd1:14579"
    }
  }'
```

The Python launcher takes the same JSON, for `http://` and `grpc://` workers:

```bash
python -m vllm_router.launch_router \
  --host 0.0.0.0 --port 8000 \
  --worker-urls http://pd0:8000 --policy random \
  --epd-config '{"encoder_urls": ["http://e0:8000"]}'
```

`image_url`, `video_url`, and `audio_url` parts go to an encoder. `input_audio`
is not encoded on this path: the part is forwarded unchanged and the consumer
preprocesses it. The gRPC path does encode `input_audio`. A video whose audio
track is loaded is reported as two features, which this path does not match, so
the consumer preprocesses that video too. With Mooncake, do not mix either one
with other media in a request: the consumer can wait for a transfer that never
arrives and time out.

`consumer_zmq_addrs` maps each configured PD HTTP URL to that worker's EC
control address. The PD worker is selected before encoding so the producer and
the HTTP request use the same destination. PD responses, including SSE streams,
use the existing transparent forwarding path.

## Program scheduling

| Topology | With Program scheduling |
| --- | --- |
| HTTP E+PD, HTTP E→P→D | Supported |
| gRPC E+PD | Supported. Media is encoded before dispatch. With Mooncake that is after Program admission, which then uses the token estimate, and KV-aware placement sees the marker prompt |
| gRPC E→P→D | Refused at startup |

A gRPC Program P/D turn has its own dispatch path. It scores and admits the
turn on the marker prompt, holds its Program permits, and sends P and D without
running the encoder stage. A media request would then fail with 500 after it
was admitted. The router refuses the combination at startup so that this
cannot happen per request.

Supporting it needs more than calling the encoder on that path:

- Program permits and KV-aware placement should use the expanded prompt length.
  Mooncake encodes only after P is chosen, so the turn has to be repriced then.
- An encoder failure must release the Program permits, turn, and reservation.
- Local prefill and P re-planning must keep the encoded features and the
  Mooncake target consistent.
- D must never receive raw media, including after a raw fallback.

Until then, run gRPC E→P→D without Program scheduling, or use gRPC E+PD or
HTTP E→P→D with it.

## Separate prefill and decode

Add `--epd-config` to the existing static P/D router. Its EC control address map
must reference **P**, not D. P is an EC consumer and KV producer; D is only a KV
consumer. D gets the same featured prompt and no EC handles.
For Qwen3.5 with current vLLM NIXL KV transfer, P and D also require
`VLLM_SSM_CONV_STATE_LAYOUT=DS` for Mamba state transfer.

```bash
target/release/vllm-router --host 0.0.0.0 --port 8000 \
  --vllm-pd-disaggregation --kv-connector nixl \
  --prefill grpc://p0:50051 --prefill grpc://p1:50051 \
  --decode grpc://d0:50051 --decode grpc://d1:50051 --policy random \
  --epd-config '{
    "encoder_urls": ["grpc://e0:50051", "grpc://e1:50051"],
    "consumer_zmq_addrs": {
      "grpc://p0:50051": "tcp://p0:14579",
      "grpc://p1:50051": "tcp://p1:14579"
    }
  }'
```

The router selects P/D, prepares encoder features for P, then uses the existing KV
handoff. D receives the same featured prompt with KV transfer parameters,
without P's EC handles. P errors or missing NIXL KV handles stop the pipeline.
Dynamic P/D discovery is not supported with EPD yet.

## P/D service readiness

The downstream P/D Router's `GET /readiness` reports the healthy and total
worker counts for Prefill and Decode. The `pd_service` object identifies
version 1 of the service summary and includes a timestamped sample of
Router-tracked in-flight work for both stages:

```json
{
  "status": "ready",
  "prefill": {"healthy": 1, "total": 1},
  "decode": {"healthy": 2, "total": 2},
  "pd_service": {
    "version": 1,
    "load_sample": {
      "sampled_at_unix_ms": 1798900000000,
      "prefill_in_flight": 1,
      "decode_in_flight": 3
    }
  }
}
```

The timestamp is the Unix time in milliseconds when the downstream Router
sampled its local request counters. Consume that timestamp when deciding
whether to reuse a previous sample. These counters describe Router-tracked
work at each stage, including registered DP ranks. Each stage counts
independently. When one stage has no healthy workers, `/readiness` returns
HTTP 503 with the same summary and a reason.

## Data-parallel consumers

E and P/PD instance counts are independent. For example, 2E+1PD or 4E+2PD
can use different numbers of encoder and worker URLs with DP left at 1/unset.

For combined PD, set `--intra-node-data-parallel-size` to the server's DP size.
For separate P/D, each endpoint's DP size is discovered from `/metrics`; the flag
is only a fallback when metrics are unavailable. The router
selects a replica before encoding and pins the worker request to that replica
using `X-data-parallel-rank`. Encoders remain separate instances; this flag does
not expand encoder URLs or override the EC backend's producer constraints.

For Mooncake PUSH, provide one control address per replica using `@rank` keys:

```bash
target/release/vllm-router --host 0.0.0.0 --port 8000 \
  --worker-urls grpc://pd0:50051 --intra-node-data-parallel-size 2 \
  --epd-config '{
    "encoder_urls": ["grpc://e0:50051", "grpc://e1:50051"],
    "consumer_zmq_addrs": {
      "grpc://pd0:50051@0": "tcp://pd0:14579",
      "grpc://pd0:50051@1": "tcp://pd0:14580"
    }
  }'
```

Mooncake assigns replica `r` the control port `ec_port + r * TP`; list each
replica's first TP shard. The example above assumes TP=1. With separate P/D,
the map references P replicas, not D, including all discovered ranks when P
endpoints have different DP sizes. With DP>1, URLs explicitly ending in `@rank`
remain pinned to that replica rather than being expanded again. Startup and
worker-add operations reject ranks outside the endpoint's DP size, including
separate P and D endpoints. The map is checked against the resolved workers
during router construction, after DP discovery. `ConfigValidator::validate()`
checks configuration syntax, not map coverage. Missing rank mappings fail before
encoder dispatch and identify the missing URL. NIXL PULL and
ECExampleConnector need no address map. DP=1 keeps the unsuffixed keys shown above.
The shared P/D discovery path also rejects invalid candidate snapshots instead
of routing through a partially filtered pool.

```bash
cargo test --features cpu,ready --test test_pd_routing test_epd_handoff
cargo test --features cpu,ready --test grpc_epd_routing
```

Focused tests:

```bash
cargo test --features cpu,ready --lib -- routers::http::epd backend::encoder protocols::media
```
