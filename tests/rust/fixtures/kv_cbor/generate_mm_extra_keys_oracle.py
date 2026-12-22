#!/usr/bin/env python3
"""Generate multi-image block-hash parity vectors from the installed vLLM.

The Rust acceptance test must not re-implement the engine semantics it is
supposed to match.  This generator is run against the exact installed vLLM
Python owner and its stdout is committed as ``mm_extra_keys_oracle.json``.
The Rust test then loads the frozen vectors and exercises the literal
production ``BlockKeyGenerator``.

It uses only the installed owner modules:

* ``vllm.v1.core.kv_cache_utils._gen_mm_extra_hash_keys`` (via
  ``generate_block_hash_extra_keys``)
* ``vllm.v1.core.kv_cache_utils.hash_block_tokens``
* ``vllm.utils.hashing.sha256_cbor``

Run inside the environment that has that vLLM installed, for example::

    python3 generate_mm_extra_keys_oracle.py > mm_extra_keys_oracle.json

The generated JSON records the vLLM version, the exact owner file digest and
the exact ``_gen_mm_extra_hash_keys`` source digest so drifted owners are
visible instead of silently accepted.
"""

import hashlib
import inspect
import json
import os
from types import SimpleNamespace

import vllm
from vllm.utils.hashing import sha256_cbor
from vllm.v1.core import kv_cache_utils as kv


HASH_A = "4de7f18a2817e217a8658d9ebb2b92460614615a862572c4c162f9f822393993"
HASH_B = "b" * 64
HASH_C = "c" * 64
CONTENT_PREFIXED = "content:" + HASH_A

# Every geometry below is non-overlapping and ordered, exactly what the Router
# accepts.  Offsets are absolute prompt positions; lengths cover the
# placeholder span.  Cases are chosen to cover the acceptance matrix:
# zero/one/two/three images, several items in one block, items spanning block
# boundaries, and repeated identical identifiers at different offsets.
CASES = [
    {
        "name": "zero_images_plain_chain",
        "seed": "vllm-none-hash",
        "block_size": 8,
        "token_ids": list(range(24)),
        "features": [],
    },
    {
        "name": "one_image_spanning_two_blocks",
        "seed": "vllm-none-hash",
        "block_size": 8,
        "token_ids": list(range(32)),
        "features": [(HASH_A, 3, 6)],
    },
    {
        "name": "two_images_in_separate_blocks",
        "seed": "vllm-none-hash",
        "block_size": 8,
        "token_ids": list(range(32)),
        "features": [(HASH_A, 2, 2), (HASH_B, 9, 3)],
    },
    {
        "name": "three_images_in_one_block",
        "seed": "vllm-none-hash",
        "block_size": 16,
        "token_ids": list(range(32)),
        "features": [(HASH_A, 1, 2), (HASH_B, 4, 3), (HASH_C, 10, 2)],
    },
    {
        "name": "three_images_spanning_and_crossing_blocks",
        "seed": "vllm-none-hash",
        "block_size": 8,
        "token_ids": list(range(40)),
        "features": [(HASH_A, 0, 6), (HASH_B, 6, 6), (HASH_C, 14, 10)],
    },
    {
        "name": "feature_ends_exactly_at_block_boundary",
        "seed": "vllm-none-hash",
        "block_size": 8,
        "token_ids": list(range(24)),
        "features": [(HASH_A, 0, 8)],
    },
    {
        "name": "repeated_identical_image_in_one_block",
        "seed": "vllm-none-hash",
        "block_size": 16,
        "token_ids": list(range(32)),
        "features": [(HASH_A, 2, 2), (HASH_A, 5, 2)],
    },
    {
        "name": "repeated_identical_image_across_blocks",
        "seed": "vllm-none-hash",
        "block_size": 8,
        "token_ids": list(range(24)),
        "features": [(HASH_A, 2, 2), (HASH_A, 10, 2)],
    },
    {
        # Existing single-image HY4 vector: tokens 0..128, image 60..68,
        # block size 64, seed 0.  The Rust test pins these bytes.
        "name": "single_image_existing_seed_zero_vector",
        "seed": "0",
        "block_size": 64,
        "token_ids": list(range(128)),
        "features": [(HASH_A, 60, 8)],
    },
    {
        "name": "single_image_content_prefix_seed_zero_vector",
        "seed": "0",
        "block_size": 64,
        "token_ids": list(range(128)),
        "features": [(CONTENT_PREFIXED, 60, 8)],
    },
    {
        # Multi-image vector used by the placement-credit test; seed 0 matches
        # the test-only SourceBinding constructor. The trailing token is not
        # part of a complete block but keeps the reusable-prompt cap at 32 so a
        # four-block prefix is claimable.
        "name": "multi_image_seed_zero_credit_vector",
        "seed": "0",
        "block_size": 8,
        "token_ids": list(range(33)),
        "features": [(HASH_A, 3, 6), (HASH_B, 20, 4), (HASH_A, 26, 2)],
    },
]


def mm_features(items):
    return [
        SimpleNamespace(
            identifier=identifier,
            mm_position=SimpleNamespace(offset=offset, length=length),
        )
        for identifier, offset, length in items
    ]


def block_hashes(case, root):
    """Run the installed block-hash owner over one case.

    This mirrors the zero-lookahead loop in
    ``kv_cache_utils.get_request_block_hasher``: the per-block MM cursor is
    carried across blocks exactly as the engine carries it.
    """
    request = SimpleNamespace(
        mm_features=mm_features(case["features"]),
        lora_request=None,
        cache_salt=None,
        prompt_embeds=None,
        _prompt_embeds_per_block_hashes={},
    )
    block_size = case["block_size"]
    token_ids = case["token_ids"]
    hashes = []
    extra_keys = []
    previous = root
    mm_idx = 0
    for start in range(0, len(token_ids) - block_size + 1, block_size):
        end = start + block_size
        keys, mm_idx = kv.generate_block_hash_extra_keys(
            request, start, end, mm_idx
        )
        extra_keys.append(None if keys is None else [list(key) for key in keys])
        block_hash = kv.hash_block_tokens(
            sha256_cbor, previous, token_ids[start:end], keys
        )
        hashes.append(block_hash.hex())
        previous = block_hash
    return hashes, extra_keys


def main():
    # Verify the installed owner's default root against the same derivation the
    # Router uses for `vllm-none-hash`.
    os.environ.pop("PYTHONHASHSEED", None)
    kv.init_none_hash(sha256_cbor)
    default_root = bytes(kv.NONE_HASH)
    assert default_root == sha256_cbor("vllm-none-hash")

    # The test-only SourceBinding constructor uses PYTHONHASHSEED=0.
    os.environ["PYTHONHASHSEED"] = "0"
    kv.init_none_hash(sha256_cbor)
    zero_root = bytes(kv.NONE_HASH)
    assert zero_root == sha256_cbor("0")
    os.environ.pop("PYTHONHASHSEED", None)

    owner_source = inspect.getsource(kv._gen_mm_extra_hash_keys).encode()
    with open(kv.__file__, "rb") as owner_file:
        owner_file_digest = hashlib.sha256(owner_file.read()).hexdigest()

    cases = []
    for case in CASES:
        root = zero_root if case["seed"] == "0" else default_root
        hashes, extra_keys = block_hashes(case, root)
        cases.append(
            {
                "name": case["name"],
                "seed": case["seed"],
                "none_hash": root.hex(),
                "block_size": case["block_size"],
                "token_ids": case["token_ids"],
                "features": [
                    {"identifier": identifier, "offset": offset, "length": length}
                    for identifier, offset, length in case["features"]
                ],
                "block_extra_keys": extra_keys,
                "block_hashes": hashes,
            }
        )

    print(
        json.dumps(
            {
                "schema_version": 1,
                "algorithm": "sha256_cbor",
                "generated_by": (
                    "tests/rust/fixtures/kv_cbor/"
                    "generate_mm_extra_keys_oracle.py"
                ),
                "vllm_version": vllm.__version__,
                "kv_cache_utils_sha256": owner_file_digest,
                "mm_extra_keys_sha256": hashlib.sha256(owner_source).hexdigest(),
                "cases": cases,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
