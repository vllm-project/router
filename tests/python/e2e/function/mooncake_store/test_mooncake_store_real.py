"""Physical Store checks with operator-configured bindings."""

import pytest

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
    scope="module",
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
