# Physical smoke coverage and mock routing coverage

The real suite retains **two cases** on the L4 x 2 resource target, one worker
per GPU and TP=1. Actual measured hardware is identified in
[RESULTS.md](../mooncake_store_real/RESULTS.md).

| Original large scenario | Current coverage |
| --- | --- |
| Full/full, same model | Retained real full-block restoration and final-token boundary/control. |
| Full/full, different models | Mock model-prefix isolation with an own-prefix positive control; different real weights are outside the smoke scope. |
| Hybrid/full | Mock reported full/hybrid groups, restore boundaries and attention/state namespace checks; heterogeneous real-model integration is outside the smoke scope. |
| Hybrid/hybrid, same model | Retained real incomplete-block restoration, actual state removal, zero reuse and genuine-write rebuild. |
| Hybrid/hybrid, different models | Hybrid mock namespace negatives prevent mixing another model's attention/state with the receiver's own groups; different real weights/layout interoperability is outside the smoke scope. |

The real tests verify actual KV payload reads, engine external-hit/byte counters
and receiver-specific generated output. The 65 mocks verify Router credit,
dispatch, isolation, invalidation and recovery using the Store wire protocol.
Mock replies stay GPU-cold and report zero actual cached tokens.

The previous five-pair/ten-case L20 run remains historical evidence at
`873eb689b5bba82f54a697fb479ebca4723b4b65`; it is not the current selection.
Only Qwen3-0.6B and Qwen3.5-0.8B are downloaded for the current real suite.
CI placement and the ready mark remain deferred.
