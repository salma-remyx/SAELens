import math
from typing import Any, cast

import pytest
import torch
from transformer_lens.HookedTransformer import HookedRootModule

from sae_lens.analysis.feature_characterization import (
    FeatureCharacterization,
    characterize_features,
    get_feature_characterization_metrics,
)
from sae_lens.evals import get_sparsity_and_variance_metrics
from sae_lens.saes.standard_sae import StandardSAE
from sae_lens.training.activation_scaler import ActivationScaler
from tests.helpers import build_sae_cfg, random_params


def test_feature_density_counts_firing_tokens_and_dead_features_report_nan():
    feature_acts = torch.zeros(2, 6, 3)
    feature_acts[0, 0, 0] = 1.0
    feature_acts[0, 3, 0] = 0.5
    feature_acts[1, 5, 1] = 2.0
    hidden_acts = torch.randn(2, 6, 4)

    metrics = characterize_features(feature_acts, hidden_acts)

    assert set(metrics) == {
        "feature_density",
        "positional_affinity",
        "locality",
        "geometricity",
    }
    assert all(len(values) == 3 for values in metrics.values())
    assert metrics["feature_density"] == pytest.approx([2 / 12, 1 / 12, 0.0])
    assert math.isnan(metrics["positional_affinity"][2])
    assert math.isnan(metrics["locality"][2])
    assert math.isnan(metrics["geometricity"][2])


def test_positional_affinity_weights_positions_by_activation_strength():
    feature_acts = torch.zeros(1, 8, 2)
    feature_acts[0, 7, 0] = 1.0
    feature_acts[0, 2, 1] = 3.0
    feature_acts[0, 6, 1] = 1.0
    hidden_acts = torch.randn(1, 8, 4)

    metrics = characterize_features(feature_acts, hidden_acts)

    assert metrics["positional_affinity"][0] == pytest.approx(1.0)
    assert metrics["positional_affinity"][1] == pytest.approx(
        (3 * (2 / 7) + 1 * (6 / 7)) / 4
    )


def test_locality_measures_mean_contiguous_run_length():
    feature_acts = torch.zeros(2, 12, 3)
    feature_acts[:, [0, 4, 8], 0] = 1.0
    feature_acts[:, 2:6, 1] = 1.0
    feature_acts[:, :, 2] = 1.0
    hidden_acts = torch.randn(2, 12, 4)

    metrics = characterize_features(feature_acts, hidden_acts)

    assert metrics["locality"] == pytest.approx([1.0, 4.0, 12.0])


def test_geometricity_measures_clustering_of_firing_contexts():
    feature_acts = torch.zeros(1, 8, 2)
    feature_acts[0, :4, 0] = 1.0
    feature_acts[0, 4:, 1] = 1.0
    hidden_acts = torch.zeros(1, 8, 2)
    # feature 0 fires on contexts sharing a direction (varying magnitudes)
    for i in range(4):
        hidden_acts[0, i] = float(i + 1) * torch.tensor([1.0, 1.0])
    # feature 1 fires on contexts alternating between two orthogonal axes
    hidden_acts[0, 4] = torch.tensor([1.0, 0.0])
    hidden_acts[0, 5] = torch.tensor([0.0, 1.0])
    hidden_acts[0, 6] = torch.tensor([1.0, 0.0])
    hidden_acts[0, 7] = torch.tensor([0.0, 1.0])

    metrics = characterize_features(feature_acts, hidden_acts)

    assert metrics["geometricity"][0] == pytest.approx(1.0)
    assert metrics["geometricity"][1] == pytest.approx(math.sqrt(2) / 2)


def test_masked_tokens_are_excluded_and_break_runs():
    feature_acts = torch.ones(1, 8, 2)
    feature_acts[0, :4, 1] = 0.0  # feature 1 fires only on the second half
    hidden_acts = torch.randn(1, 8, 4)

    keep_first_half = torch.zeros(1, 8, dtype=torch.bool)
    keep_first_half[0, :4] = True
    first_half_metrics = characterize_features(
        feature_acts, hidden_acts, keep_first_half
    )
    # density is over evaluated (unmasked) tokens, so feature 0 fires on all
    # of them, while feature 1 only fires on masked-out tokens and is dead
    assert first_half_metrics["feature_density"] == pytest.approx([1.0, 0.0])
    assert first_half_metrics["locality"] == pytest.approx([4.0, math.nan], nan_ok=True)
    assert first_half_metrics["positional_affinity"][0] == pytest.approx(
        (0 / 7 + 1 / 7 + 2 / 7 + 3 / 7) / 4
    )
    assert math.isnan(first_half_metrics["positional_affinity"][1])

    alternating = torch.tensor([[True, True, False, False] * 2])
    alternating_metrics = characterize_features(feature_acts, hidden_acts, alternating)
    assert alternating_metrics["feature_density"] == pytest.approx([1.0, 0.5])
    assert alternating_metrics["locality"] == pytest.approx([2.0, 2.0])


def test_streaming_batches_match_single_batch():
    feature_acts = torch.rand(6, 10, 5) * (torch.rand(6, 10, 5) > 0.6)
    hidden_acts = torch.randn(6, 10, 4)

    single = characterize_features(feature_acts, hidden_acts)

    calculator = FeatureCharacterization()
    calculator.add_batch(feature_acts[:2], hidden_acts[:2])
    calculator.add_batch(feature_acts[2:5], hidden_acts[2:5])
    calculator.add_batch(feature_acts[5:], hidden_acts[5:])

    chunked = calculator.compute()
    for key, values in single.items():
        assert chunked[key] == pytest.approx(values, nan_ok=True, rel=1e-5)


class _StubActivationStore:
    """Minimal stand-in for ActivationsStore serving a fixed token batch."""

    def __init__(self, tokens: torch.Tensor) -> None:
        self.tokens = tokens

    def get_batch_tokens(self, batch_size_prompts: int) -> torch.Tensor:
        return self.tokens[:batch_size_prompts]


class _StubHookedModel(HookedRootModule):
    """Minimal stand-in model caching deterministic activations per hook."""

    def __init__(self, hook_name: str, d_in: int) -> None:
        super().__init__()
        self.hook_name = hook_name
        self.d_in = d_in

    def run_with_cache(
        self, *model_args: Any, **model_kwargs: Any
    ) -> tuple[None, dict[str, torch.Tensor]]:
        tokens = cast(torch.Tensor, model_args[0])
        scales = torch.arange(1, self.d_in + 1, dtype=torch.float32)
        cache = {
            self.hook_name: torch.sin(tokens.unsqueeze(-1).float() * scales * 0.05)
        }
        return None, cache


def test_get_feature_characterization_metrics_matches_evals_feature_density():
    sae = StandardSAE(build_sae_cfg())
    random_params(sae)
    sae.cfg.metadata.hook_name = "blocks.0.hook_resid_post"

    hook_name = "blocks.0.hook_resid_post"
    tokens = torch.randint(0, 1000, (4, 16))
    model = _StubHookedModel(hook_name, d_in=64)
    store = _StubActivationStore(tokens)
    ignore_tokens = [7]

    characterization = get_feature_characterization_metrics(
        sae=sae,
        model=model,
        activation_store=cast(Any, store),
        activation_scaler=ActivationScaler(),
        n_batches=2,
        eval_batch_size_prompts=4,
        ignore_tokens=ignore_tokens,
    )
    _, evals_feature_metrics = get_sparsity_and_variance_metrics(
        sae=sae,
        model=model,
        activation_store=cast(Any, store),
        activation_scaler=ActivationScaler(),
        n_batches=2,
        compute_l2_norms=False,
        compute_sparsity_metrics=False,
        compute_variance_metrics=False,
        compute_featurewise_density_statistics=True,
        eval_batch_size_prompts=4,
        model_kwargs={},
        ignore_tokens=ignore_tokens,
    )

    assert len(characterization["feature_density"]) == sae.cfg.d_sae
    assert characterization["feature_density"] == pytest.approx(
        evals_feature_metrics["feature_density"], rel=1e-5
    )
    for i, density in enumerate(characterization["feature_density"]):
        if density > 0:
            assert 0.0 <= characterization["positional_affinity"][i] <= 1.0
            assert characterization["locality"][i] >= 1.0
            assert -1.0 <= characterization["geometricity"][i] <= 1.0
