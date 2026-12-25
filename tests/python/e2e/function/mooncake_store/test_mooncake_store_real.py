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
    "real_store_pair,length_class",
    [
        pytest.param("full-full-same", "full-block", id="full-full-same-full-block"),
        pytest.param(
            "hybrid-hybrid-same",
            "incomplete-block",
            id="hybrid-hybrid-same-incomplete-block",
        ),
    ],
    indirect=["real_store_pair"],
)
def test_real_store_restore(real_store_pair, length_class):
    pair = real_store_pair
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


@pytest.mark.parametrize("real_store_pair", ["full-full-same"], indirect=True)
def test_real_store_automatic_discovery(real_store_pair):
    pair = real_store_pair
    try:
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
        tokens = pair.prompt("full-block")
        baseline = pair.baseline(1, tokens)
        pair.restore(0, 1, tokens, baseline)
    finally:
        # Module-scoped workers are also used by the configured restore case.
        pair.start_router()
