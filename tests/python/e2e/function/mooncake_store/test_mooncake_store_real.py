"""Physical Store checks: configured restores and real automatic discovery."""

import json

import pytest

from tests.python.e2e.helpers.kv_runtime import wait_for

pytestmark = [
    pytest.mark.ready,
    pytest.mark.L4,
    pytest.mark.cuda,
    pytest.mark.gpu,
    pytest.mark.cards_2,
]


@pytest.mark.parametrize(
    "real_store_pair,length_class,automatic",
    [
        pytest.param(
            "full-full-same", "full-block", False, id="full-full-same-full-block"
        ),
        pytest.param(
            "full-full-same",
            "full-block",
            True,
            id="full-full-same-automatic-discovery",
        ),
        pytest.param(
            "hybrid-hybrid-same",
            "incomplete-block",
            False,
            id="hybrid-hybrid-same-incomplete-block",
        ),
    ],
    indirect=["real_store_pair"],
    scope="module",
)
def test_real_store_restore(real_store_pair, length_class, automatic):
    pair = real_store_pair
    try:
        if automatic:
            _require_automatic_discovery(pair)
        tokens = pair.prompt(length_class)
        baseline = pair.baseline(1, tokens)
        control = None
        if length_class == "full-block":
            # Prove the final whole block exists and becomes reusable with one
            # additional input token, while the exact boundary recomputes its tail.
            longer = tokens + [20001]
            control = (longer, pair.baseline(1, longer))
        pair.restore(0, 1, tokens, baseline, control)
        if pair.hybrid:
            pair.checkpoint_loss_and_rebuild(0, 1, tokens, baseline)
    finally:
        if automatic:
            # The configured case shares these module-scoped full-attention workers.
            pair.start_router()


def _require_automatic_discovery(pair):
    # Reuse the running engines, but require the production plugin's report.
    # The test-only layout probe remains an independent inventory oracle;
    # its output must never configure this Router.
    pair.start_router(automatic=True)
    reports = []

    def reported():
        reports[:] = [
            pair.get(f"{url}/kv_routing_capabilities").json() for url in pair.urls
        ]
        (pair.directory / "automatic-capabilities.json").write_text(
            json.dumps(reports, indent=2)
        )
        return all(
            len(report.get("ranks", [])) == 1
            and report["ranks"][0].get("mooncake_store") is not None
            for report in reports
        )

    wait_for(
        reported,
        f"both workers automatically report Mooncake Store access on vLLM "
        f"{pair.stack['vllm']} (see automatic-capabilities.json)",
        timeout=45,
    )
    for index, report in enumerate(reports):
        ranks = report.get("ranks", [])
        assert len(ranks) == 1, report
        access = ranks[0].get("mooncake_store")
        assert access is not None, (
            f"Worker {index} did not automatically report Mooncake Store access "
            f"on vLLM {pair.stack['vllm']}; no manual layout is permitted: {report}"
        )
        assert access["backend_id"] == pair.master_address, access
        assert access["tenant_id"] == "default", access
