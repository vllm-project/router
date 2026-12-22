"""Five real model pairs, each with full and incomplete input blocks."""

import pytest

pytestmark = [
    pytest.mark.L4,
    pytest.mark.cuda,
    pytest.mark.gpu,
    pytest.mark.cards_2,
]


@pytest.mark.parametrize("length_class", ["full-block", "incomplete-block"])
def test_real_store_restore_and_model_isolation(real_store_pair, length_class):
    pair = real_store_pair
    tokens = pair.prompt(length_class)
    # A completion is compared only with this receiver's own clean baseline.
    baselines = [pair.baseline(index, tokens) for index in range(2)]
    controls = [None, None]
    if length_class == "full-block":
        # Prove the third full block is present and usable once one input token
        # follows it; otherwise a cap regression could hide behind missing data.
        longer = tokens + [20001]
        controls = [(longer, pair.baseline(index, longer)) for index in range(2)]
    if pair.same_model:
        pair.restore(0, 1, tokens, baselines[1], controls[1])
        if pair.hybrid:
            pair.checkpoint_loss_and_rebuild(0, 1, tokens, baselines[1])
    else:
        # Both directions include an own-model positive restoration control.
        for sender, receiver in [(0, 1), (1, 0)]:
            pair.isolation(sender, receiver, tokens, baselines[receiver])
            pair.restore(
                receiver, receiver, tokens, baselines[receiver], controls[receiver]
            )
