import pytest
import torch

from sae_lens.analysis.feature_characterization import characterize_features
from sae_lens.saes.jumprelu_sae import JumpReLUSAE
from tests.helpers import build_jumprelu_sae_cfg


# The way to run this with this command:
# poetry run py.test benchmark/test_typical_analysis_workflow.py -v
def test_typical_feature_characterization_workflow():
    # A typical analysis workflow: take a trained JumpReLU SAE, encode a batch
    # of activations, and characterize each latent feature along the
    # Zeitgeist-style axes (density, positional affinity, locality,
    # geometricity) to see how its features are distributed.
    d_in = 8
    context_size = 32
    batch_size = 4

    sae = JumpReLUSAE(build_jumprelu_sae_cfg(d_in=d_in, d_sae=d_in))
    with torch.no_grad():
        identity = torch.eye(d_in)
        sae.W_enc.copy_(identity)
        sae.W_dec.copy_(identity)
        sae.b_enc.zero_()
        sae.b_dec.zero_()
        sae.threshold.fill_(0.1)

    hidden_acts = torch.zeros(batch_size, context_size, d_in)
    hidden_acts[:, 24:, 0] = 1.0  # fires only late in the context
    hidden_acts[:, :8, 1] = 1.0  # fires only early in the context
    hidden_acts[:, ::8, 2] = 1.0  # fires on isolated tokens
    # features 3 and 4 fire on isolated mid-context tokens: feature 3 on
    # scattered contexts (varied dims 5-7), feature 4 on identical ones.
    scattered_positions = [9, 13, 17, 21]
    fixed_positions = [10, 14, 18, 22]
    hidden_acts[:, scattered_positions, 3] = 1.0
    hidden_acts[:, fixed_positions, 4] = 1.0
    for position in scattered_positions:
        hidden_acts[:, position, 5:] = torch.tensor(
            [((position * 3 + 5 * k) % 7) - 3 for k in range(3)],
            dtype=torch.float32,
        )
    for position in fixed_positions:
        hidden_acts[:, position, 5:] = torch.tensor([0.3, 0.7, 0.2])

    feature_acts = sae.encode(hidden_acts)
    atlas = characterize_features(feature_acts, hidden_acts)

    # frequency: features 0 and 1 each fire on a quarter of the tokens
    assert atlas["feature_density"][0] == pytest.approx(0.25)
    assert atlas["feature_density"][1] == pytest.approx(0.25)

    # positional affinity: late feature vs early feature
    assert atlas["positional_affinity"][0] > 0.8
    assert atlas["positional_affinity"][1] < 0.2
    assert atlas["positional_affinity"][0] > atlas["positional_affinity"][1]

    # locality: feature 0 fires in one contiguous run of 8 per context,
    # feature 2 fires on isolated tokens (runs of 1)
    assert atlas["locality"][0] == 8.0
    assert atlas["locality"][2] == 1.0

    # geometricity: feature 4 fires on identical contexts (tight cluster),
    # feature 3 on scattered ones
    assert atlas["geometricity"][4] > 0.99
    assert atlas["geometricity"][3] < atlas["geometricity"][4] - 0.2
