import pytest
import torch
from transformer_lens.hook_points import HookPoint

from sae_lens.analysis.feature_ablation import (
    FeatureAblationComparison,
    compare_feature_ablation_with_controls,
    make_feature_ablation_hook,
    sample_matched_control_features,
    top_features_at_positions,
)
from sae_lens.analysis.hooked_sae_transformer import HookedSAETransformer
from sae_lens.saes.sae import SAEMetadata
from sae_lens.saes.standard_sae import StandardSAE, StandardSAEConfig
from tests.helpers import TINYSTORIES_MODEL, random_params

MODEL = TINYSTORIES_MODEL
ACT_NAME = "blocks.0.hook_mlp_out"
PROMPT = "Once upon a time there was a little girl who lived in a small house"


@pytest.fixture(scope="module")
def model():
    model = HookedSAETransformer.from_pretrained(MODEL, device="cpu")
    yield model
    model.reset_saes()  # type: ignore[attr-defined]


def make_random_sae(model: HookedSAETransformer) -> StandardSAE:
    sae = StandardSAE(
        StandardSAEConfig(
            d_in=model.cfg.d_model,
            d_sae=model.cfg.d_model * 2,
            dtype="float32",
            device="cpu",
            metadata=SAEMetadata(
                model_name=MODEL,
                hook_name=ACT_NAME,
                prepend_bos=True,
            ),
        )
    )
    random_params(sae)
    # A random b_dec is subtracted from the SAE input inside encode, which
    # saturates the ReLU and yields all-zero activations; zero it so the
    # random encoder/decoder actually produce active features.
    with torch.no_grad():
        sae.b_dec.zero_()
    return sae


def test_ablation_hook_zeroes_only_requested_features_and_positions():
    acts = torch.rand(2, 6, 5) * 3.0
    positions = [1, 4]
    features = [0, 3]
    hook = make_feature_ablation_hook(features, positions)
    ablated = hook(acts, HookPoint())
    expected = acts.clone()
    for position in positions:
        for feature in features:
            expected[:, position, feature] = 0.0
    assert torch.equal(ablated, expected)
    assert (acts[:, 1, 3] > 0).all()


def test_top_features_at_positions_ranks_by_total_activation():
    acts = torch.zeros(5, 4)
    acts[1, 2] = 5.0
    acts[3, 2] = 1.0
    acts[1, 0] = 4.0
    acts[2, 1] = 9.0
    assert top_features_at_positions(acts, [1, 3], k=2).tolist() == [2, 0]


def test_sample_matched_controls_use_active_non_target_features_uniformly():
    acts = torch.zeros(4, 6)
    acts[1, 0] = 2.0
    acts[2, 0] = 1.5
    acts[1, 3] = 1.0
    acts[2, 3] = 0.5
    acts[1, 5] = 0.3
    acts[2, 5] = 0.7
    acts[0, 4] = 9.0
    controls = sample_matched_control_features(
        acts, feature_indices=[3], positions=[1, 2], num_control_sets=1000
    )
    assert controls.shape == (1000, 1)
    assert set(controls[:, 0].tolist()) == {0, 5}
    n_first = controls[:, 0].eq(0).sum().item()
    assert n_first == pytest.approx(500, abs=65)


def test_sample_matched_controls_requires_enough_active_features():
    acts = torch.zeros(3, 4)
    acts[0, 1] = 1.0
    with pytest.raises(ValueError):
        sample_matched_control_features(
            acts, feature_indices=[1], positions=[0], num_control_sets=1
        )


def test_ablation_through_model_forward_zeroes_exactly_target_coordinates(model):
    sae = make_random_sae(model)
    tokens = model.to_tokens(PROMPT)
    hook_name = ACT_NAME + ".hook_sae_acts_post"
    _, cache = model.run_with_cache_with_saes(tokens, saes=[sae])
    acts = cache[hook_name][0]
    positions = [2, 5, 8]
    feature = int(top_features_at_positions(acts, positions, k=1)[0])
    model.add_sae(sae)
    with model.hooks(
        fwd_hooks=[(hook_name, make_feature_ablation_hook([feature], positions))]
    ):
        _, cache_ablated = model.run_with_cache(tokens)
    model.reset_saes()  # type: ignore[attr-defined]
    acts_ablated = cache_ablated[hook_name][0]
    expected = acts.clone()
    expected[positions, feature] = 0.0
    assert torch.equal(acts_ablated, expected)


def test_compare_feature_ablation_with_controls_isolates_dominant_feature(model):
    sae = make_random_sae(model)
    tokens = model.to_tokens(PROMPT)
    positions = [2, 4, 6, 8]
    _, cache = model.run_with_cache_with_saes(tokens, saes=[sae])
    acts = cache[ACT_NAME + ".hook_sae_acts_post"][0]
    feature = int(top_features_at_positions(acts, positions, k=1)[0])
    with torch.no_grad():
        sae.W_dec[feature] = sae.W_dec[feature] * 25.0
    result = compare_feature_ablation_with_controls(
        model, sae, tokens, [feature], positions, num_control_sets=5
    )
    assert isinstance(result, FeatureAblationComparison)
    assert result.baseline_log_probs.shape == (4,)
    assert result.ablated_log_probs.shape == (4,)
    assert result.control_log_probs.shape == (5, 4)
    assert result.selectivity.shape == (4,)
    target_effect = result.ablation_effect.abs().mean()
    controls = (result.control_log_probs - result.baseline_log_probs).abs().mean()
    assert target_effect > 0
    assert target_effect > controls


def test_compare_rejects_invalid_positions(model):
    sae = make_random_sae(model)
    tokens = model.to_tokens(PROMPT)
    last = tokens.shape[1] - 1
    with pytest.raises(ValueError):
        compare_feature_ablation_with_controls(
            model, sae, tokens, [0], [last], num_control_sets=1
        )
    with pytest.raises(ValueError):
        compare_feature_ablation_with_controls(model, sae, tokens, [0], [-3])
