# Encode load accounting per media item

[Router #412](https://github.com/vllm-project/router/issues/412) tracks the static
Encode registry. The Phase 1 candidate in [#384](https://github.com/vllm-project/router/pull/384)
accounts for each outstanding encoder HTTP batch until its response is consumed.
The same count can represent one image or a batch of eight. A request-wide
routing key also gives every item in a request the same affinity. This proposal
describes the input a future policy could use and tests the load signal in isolation.

## Proposed policy input

Give Encode selection one descriptor for each raw media item, before grouping
selected items into HTTP batches:

| Field | Semantics |
| --- | --- |
| `key` | Optional opaque media identity scoped to the model, modality and preprocessing configuration. Reuse an existing identity if it has matching scope. The same media presented in another prompt should receive the same key within that scope. |
| `cost` | Positive estimate of encoder work on a common scale within the eligible worker pool. An initial value of `1` represents one item. A future estimate can account for image patches or video frames if available before dispatch. |

The current `MediaItem.content_id` comes from an input UUID or a hash of the
media URL. A URL hash identifies the reference and can be an affinity hint. A
verified content identity would be needed for any stronger cache-equivalence
claim. Scope caller-provided identity to its trust boundary. When a usable key
is unavailable, affinity has no preference and selection can use its ordinary
fallback. An existing embeds input contributes no encoder work.

The work descriptor allows a load policy to sum costs and an affinity policy
to hash a key. Each dispatch of an item has its own reservation, including
repeated occurrences of the same key. Reserve before placing the next item if
that item's decision should see already selected work. Group reservations by
encoder for transport, and release them once the corresponding response is
consumed or the local attempt exits on error or cancellation. Accounting ends
at the router's observation boundary. Backend work may outlive cancellation.
The review scope is the descriptor and the measurement. A later change can
settle reservation concurrency and policy integration after agreement on the descriptor.

## Replay

```bash
python3 benches/backend/bench_encode_item_load.py > encode-item-load-results.json
python3 -m unittest discover -s benches/backend -p 'test_encode_item_load.py' -v
```

Two mock encoders process batches in FIFO order, one at a time. A batch occupies
an encoder for `2 ms + 8 ms × item count` in a simulated clock. Both accounting
methods keep queued and executing batches outstanding until completion. For
each seed the same 240 background batches arrive at the same times and alternate
encoders. Mixed runs shuffle 60 batches of each size (1, 2, 5 and 8). The control
uses one item per batch. After 503 ms, one-item probes arrive every 16 ms while
background traffic continues. Only probes are placed by the two scores under
comparison. Both choose the lower score and use the same alternating tie break.

Each row summarizes eight paired replays. Queue P95 uses nearest rank for the
delay from probe arrival to the start of service. The outstanding item gap is
the mean absolute difference between encoders just before probe routing.

| Background interval and mix | Probes per replay | Median queue P95, batch / item count (ms) | Paired P95 change range, item minus batch (ms) | Median mean item gap, batch / item count |
| --- | ---: | ---: | ---: | ---: |
| 32 ms, single item | 447 | 0 / 0 | 0 to 0 | 0.50 / 0.50 |
| 52 ms, mixed | 746 | 12 / 7 | −6 to −3 | 3.42 / 3.41 |
| 32 ms, mixed | 447 | 60 / 49 | −18 to −6 | 4.27 / 3.86 |

With identical item costs, item count reduced probe queue P95 in every mixed
pair, and the two scores made exactly the same choices in the single-item
control. The light case showed little change in the outstanding item gap.
The JSON also reports completion latency. Each probe has the same 10 ms mock
service time, so completion and queue P95 change by the same amount.

This replay isolates the accounting signal. Real encoders can batch across
HTTP calls, overlap service, hit a cache, or spend different time per item. The
replay has fixed background placement, uniform item costs and no transport or
model execution. Its latency values apply to the mock, and the benefit of a
production policy needs measurement under real serving workloads.
