import math
from typing import cast

import pytest
import torch
from transformer_lens.HookedTransformer import HookedRootModule

from sae_lens.saes.standard_sae import StandardSAE
from sae_lens.saes.topk_sae import TopKSAE
from sae_lens.training.activation_scaler import ActivationScaler
from sae_lens.trustworthiness_evals import (
    get_recovery_gap_metrics,
    get_scope_metrics,
    get_trustworthiness_metrics,
    keep_random_k_acts,
    keep_topk_acts,
    per_input_relative_reconstruction_error,
    run_trustworthiness_evals,
)
from tests.helpers import (
    assert_close,
    build_sae_cfg,
    build_topk_sae_cfg,
    random_params,
)


def build_direction_sae(
    directions: torch.Tensor, encoder_gain: torch.Tensor | None = None
) -> StandardSAE:
    """StandardSAE with unit-norm decoder rows and an optionally rescaled tied encoder."""
    d_sae, d_in = directions.shape
    sae = StandardSAE(build_sae_cfg(d_in=d_in, d_sae=d_sae))
    unit_directions = directions / directions.norm(dim=-1, keepdim=True)
    gain = torch.ones(d_sae) if encoder_gain is None else encoder_gain
    with torch.no_grad():
        sae.W_dec.copy_(unit_directions)
        sae.W_enc.copy_((unit_directions * gain.unsqueeze(-1)).T)
        sae.b_enc.zero_()
        sae.b_dec.zero_()
    return sae


def positive_orthant_inputs(n: int, basis: torch.Tensor) -> torch.Tensor:
    """Inputs whose basis coordinates are positive, up to mild noise."""
    d_in = basis.shape[0]
    coordinates = torch.rand(n, d_in) + 0.1 * torch.randn(n, d_in)
    return coordinates @ basis


def test_keep_topk_acts_selects_the_largest_activations():
    activations = torch.rand(100, 64)
    activations[torch.rand_like(activations) < 0.5] = 0.0

    surfaced = keep_topk_acts(activations, 8)

    assert_close(surfaced.sum(dim=-1), activations.topk(8, dim=-1).values.sum(dim=-1))
    assert (surfaced[activations == 0.0] == 0.0).all()
    assert torch.equal(
        (surfaced > 0).sum(dim=-1), (activations > 0).sum(dim=-1).clamp(max=8)
    )


def test_keep_random_k_acts_selects_active_features_uniformly():
    activations = torch.rand(100, 64)
    activations[torch.rand_like(activations) < 0.5] = 0.0

    random_acts = keep_random_k_acts(activations, 8)

    assert (random_acts[activations == 0.0] == 0.0).all()
    assert torch.equal(
        (random_acts > 0).sum(dim=-1), (activations > 0).sum(dim=-1).clamp(max=8)
    )

    dense = torch.rand(4000, 64)
    selection_frequency = (keep_random_k_acts(dense, 8) > 0).float().mean(dim=0)
    assert (selection_frequency - 8 / 64).abs().max() < 0.02


def test_per_input_relative_reconstruction_error_matches_closed_form():
    basis = torch.linalg.qr(torch.randn(8, 8)).Q.T
    sae = build_direction_sae(basis)

    coordinates = torch.randn(2000, 8)
    rel_err = per_input_relative_reconstruction_error(sae, coordinates @ basis)

    # tied encoder/decoder on an orthonormal basis only drops the negative
    # coordinates, so the residual norm is exactly the negative-part norm
    expected = coordinates.clamp(max=0.0).norm(dim=-1) / coordinates.norm(dim=-1)
    assert_close(rel_err, expected, atol=1e-5)

    positive_coordinates = torch.rand(500, 8)
    positive_rel_err = per_input_relative_reconstruction_error(
        sae, positive_coordinates @ basis
    )
    assert positive_rel_err.max() < 1e-5


def test_scope_metrics_separate_in_distribution_inputs_from_blind_directions():
    # a tied encoder/decoder on an orthonormal basis reconstructs the positive
    # orthant exactly and nothing else, so the negative orthant is out of scope
    basis = torch.linalg.qr(torch.randn(16, 16)).Q.T
    sae = build_direction_sae(basis)

    reference = positive_orthant_inputs(4000, basis)
    in_distribution_probe = positive_orthant_inputs(4000, basis)
    blind_probe = -positive_orthant_inputs(4000, basis)

    in_distribution = get_scope_metrics(sae, in_distribution_probe, reference)
    out_of_distribution = get_scope_metrics(sae, blind_probe, reference)

    assert in_distribution["in_scope"] is True
    assert in_distribution["delta_rel_err"] == pytest.approx(0.0, abs=0.01)
    assert in_distribution["in_scope_fraction"] == pytest.approx(0.95, abs=0.025)

    assert out_of_distribution["in_scope"] is False
    assert out_of_distribution["delta_rel_err"] > 0.5
    assert out_of_distribution["in_scope_fraction"] < 0.01


def test_recovery_gap_metrics_surfaced_topk_that_carries_the_concept():
    sae = build_direction_sae(torch.randn(32, 16))
    concept = sae.W_dec[0].detach().clone()
    baseline = torch.randn(1500, 16)
    probe = baseline + 4.0 * concept

    metrics = get_recovery_gap_metrics(sae, probe, baseline, k=4, n_random=100)

    assert metrics["surfaced_set_carries_concept"] is True
    assert metrics["full_code_decodability"] > 0.8
    assert metrics["surfaced_decodability"] > 0.7
    assert (
        metrics["random_decodability_mean"]
        < metrics["surfaced_decodability"] - 0.25
    )
    assert metrics["random_permutation_p_value"] < 0.05


def test_trustworthiness_metrics_detect_a_concept_missing_from_the_surfaced_set():
    # six loud distractor features always occupy the surfaced top-k, while the
    # concept is spread thinly across eight features, so it reconstructs
    # perfectly yet never surfaces
    basis = torch.linalg.qr(torch.randn(16, 16)).Q.T
    filler_directions = torch.randn(18, 16)
    directions = torch.cat([basis[:6], basis[6:8], basis[8:16], filler_directions])
    encoder_gain = torch.cat([torch.ones(16), 0.05 * torch.ones(18)])
    sae = build_direction_sae(directions, encoder_gain)
    concept = basis[8:16].sum(dim=0) / math.sqrt(8.0)

    baseline = 6.0 * basis[:6].sum(dim=0) + 0.1 * torch.randn(2000, 16)

    metrics = get_trustworthiness_metrics(
        sae, baseline, concept, k=4, concept_scale=2.0
    )

    # axis 1: the concept-bearing inputs reconstruct exactly like the reference
    assert metrics["scope"]["in_scope"] is True
    assert metrics["scope"]["delta_rel_err"] == pytest.approx(0.0, abs=0.02)

    # axis 2: the surfaced set decodes the concept no better than random latents
    assert metrics["recovery_gap"]["full_code_decodability"] > 0.8
    assert metrics["recovery_gap"]["surfaced_decodability"] == pytest.approx(
        0.0, abs=0.05
    )
    assert metrics["recovery_gap"]["recovery_gap"] > 0.5
    assert metrics["recovery_gap"]["random_permutation_p_value"] > 0.5
    assert metrics["recovery_gap"]["surfaced_set_carries_concept"] is False


def test_recovery_gap_is_zero_when_k_matches_the_sae_sparsity():
    sae = TopKSAE(
        build_topk_sae_cfg(d_in=64, d_sae=256, k=16, apply_b_dec_to_input=False)
    )
    random_params(sae)
    baseline = torch.randn(500, 64)
    concept = torch.randn(64)

    metrics = get_recovery_gap_metrics(
        sae, baseline + 3.0 * concept, baseline, k=16, n_random=20
    )

    assert metrics["recovery_gap"] == pytest.approx(0.0, abs=1e-7)
    assert metrics["surfaced_decodability"] == pytest.approx(
        metrics["full_code_decodability"], abs=1e-7
    )


class StubHookedModel:
    """Stand-in for the model side of the evals contract."""

    def __init__(self, hook_name: str, d_in: int):
        self.hook_name = hook_name
        self.frequencies = torch.arange(1, d_in + 1) * 0.31
        self.tokenizer = None

    def run_with_cache(self, batch_tokens: torch.Tensor, **kwargs):
        acts = torch.sin(batch_tokens.unsqueeze(-1).float() * self.frequencies)
        return None, {self.hook_name: acts}


def test_run_trustworthiness_evals_matches_metrics_on_the_cached_activations():
    cfg = build_sae_cfg(d_in=16, d_sae=64, apply_b_dec_to_input=False)
    cfg.metadata.hook_name = "blocks.0.hook_mlp_out"
    sae = StandardSAE(cfg)
    random_params(sae)
    stub_model = StubHookedModel("blocks.0.hook_mlp_out", 16)
    model = cast(HookedRootModule, stub_model)
    concept_direction = torch.randn(16)
    scaler = ActivationScaler(scaling_factor=2.0)
    batch_tokens = torch.randint(0, 1000, (8, 12))
    batch_tokens[:, 0] = 0

    metrics = run_trustworthiness_evals(
        sae,
        model,
        scaler,
        batch_tokens,
        concept_direction,
        k=8,
        concept_scale=3.0,
        exclude_special_tokens=[0],
    )

    acts = torch.sin(batch_tokens.unsqueeze(-1).float() * stub_model.frequencies)
    scaled_acts = scaler.scale(acts)[:, 1:].reshape(-1, 16)
    expected = get_trustworthiness_metrics(
        sae, scaled_acts, concept_direction, k=8, concept_scale=3.0
    )

    assert metrics["scope"]["probe_rel_err_mean"] == pytest.approx(
        expected["scope"]["probe_rel_err_mean"]
    )
    assert metrics["scope"]["reference_rel_err_mean"] == pytest.approx(
        expected["scope"]["reference_rel_err_mean"]
    )
    assert metrics["scope"]["delta_rel_err"] == pytest.approx(
        expected["scope"]["delta_rel_err"]
    )
    assert metrics["scope"]["in_scope_fraction"] == pytest.approx(
        expected["scope"]["in_scope_fraction"]
    )
    assert metrics["recovery_gap"]["full_code_decodability"] == pytest.approx(
        expected["recovery_gap"]["full_code_decodability"]
    )
    assert metrics["recovery_gap"]["surfaced_decodability"] == pytest.approx(
        expected["recovery_gap"]["surfaced_decodability"]
    )
    assert metrics["recovery_gap"]["recovery_gap"] == pytest.approx(
        expected["recovery_gap"]["recovery_gap"]
    )
