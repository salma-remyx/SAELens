import pytest
import torch

from sae_lens.analysis.trustworthiness import (
    concept_decodability,
    get_input_scope_metrics,
    get_recovery_gap_metrics,
    per_input_relative_reconstruction_error,
)
from sae_lens.saes.standard_sae import StandardSAE
from sae_lens.saes.topk_sae import TopKSAE
from tests.helpers import build_sae_cfg, build_topk_sae_cfg, random_params


def identity_topk_sae(k: int) -> TopKSAE:
    cfg = build_topk_sae_cfg(d_in=8, d_sae=8, k=k, rescale_acts_by_decoder_norm=False)
    sae = TopKSAE(cfg)
    with torch.no_grad():
        sae.W_enc.copy_(torch.eye(8))
        sae.W_dec.copy_(torch.eye(8))
        sae.b_enc.zero_()
        sae.b_dec.zero_()
    return sae


def test_per_input_relative_reconstruction_error_matches_relu_negative_part():
    sae = identity_topk_sae(k=8)
    x = torch.tensor(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            [-3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    rel_err = per_input_relative_reconstruction_error(sae, x)
    # with identity weights the reconstruction is relu(x), so the error is
    # exactly the negative part of each row.
    assert rel_err.tolist() == pytest.approx([0.0, 3.0 / 5.0, 0.0])


def test_input_scope_floor_flags_inputs_the_sae_cannot_encode():
    sae = identity_topk_sae(k=8)
    reference = torch.rand(64, 8)
    positive_probe = torch.rand(32, 8)
    negative_probe = -torch.rand(32, 8) - 0.1
    probe = torch.cat([positive_probe, negative_probe])
    metrics = get_input_scope_metrics(sae, probe, reference)
    # the reference is reconstructed exactly, so the floor is exactly zero
    # and only the all-positive rows pass it.
    assert metrics["input_scope_floor"] == pytest.approx(0.0)
    assert metrics["input_scope_fraction_in_scope"] == pytest.approx(0.5)
    assert metrics["input_scope_rel_err_mean"] == pytest.approx(0.5)


def test_recovery_gap_fires_when_topk_drops_the_concept_latent():
    sae = identity_topk_sae(k=4)
    base = torch.tensor([[0.0, 0.0, 0.0, 0.0, 5.0, 5.0, 5.0, 5.0]])
    concept = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    metrics = get_recovery_gap_metrics(
        sae, base, concept, amplitude=1.0, n_random_sets=500
    )
    # the concept latent is dominated out of the top-4 selection, so the
    # surfaced set carries none of the concept while the full code recovers
    # all of it, and random 4-latent sets do no worse than the surfaced set.
    assert metrics["concept_decodability_full"] == pytest.approx(1.0)
    assert metrics["concept_decodability_surfaced"] == pytest.approx(0.0)
    assert metrics["recovery_gap"] == pytest.approx(1.0)
    assert metrics["recovery_gap_ci95_lower"] == pytest.approx(1.0)
    assert metrics["recovery_gap_ci95_upper"] == pytest.approx(1.0)
    assert metrics["surfaced_set_size"] == pytest.approx(4.0)
    assert metrics["concept_decodability_random_mean"] == pytest.approx(0.5, abs=0.09)
    assert metrics["concept_decodability_random_p_value"] == pytest.approx(1.0)


def test_recovery_gap_is_zero_when_surfaced_set_carries_the_concept():
    sae = identity_topk_sae(k=4)
    base = torch.zeros(2, 8)
    concept = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    metrics = get_recovery_gap_metrics(
        sae, base, concept, amplitude=1.0, n_random_sets=500
    )
    # the only active latent is the concept latent, so selection is faithful.
    assert metrics["concept_decodability_full"] == pytest.approx(1.0)
    assert metrics["concept_decodability_surfaced"] == pytest.approx(1.0)
    assert metrics["recovery_gap"] == pytest.approx(0.0)
    assert metrics["surfaced_set_size"] == pytest.approx(1.0)
    # a random single latent carries the concept only 1/8 of the time
    assert metrics["concept_decodability_random_mean"] == pytest.approx(0.125, abs=0.06)
    assert metrics["concept_decodability_random_p_value"] < 0.25


@pytest.mark.parametrize("architecture", ["topk", "standard"])
def test_recovery_gap_equals_decodability_of_dropped_latents(architecture: str):
    if architecture == "topk":
        sae = TopKSAE(build_topk_sae_cfg(k=16))
    else:
        sae = StandardSAE(build_sae_cfg())
    random_params(sae)
    base = torch.randn(256, 64)
    concept = torch.randn(64)
    amplitude = 2.0
    metrics = get_recovery_gap_metrics(
        sae, base, concept, amplitude=amplitude, n_random_sets=5
    )
    # decode is linear, so the gap must equal the decodability of the code
    # footprint on latents the surfaced set leaves out, and the full code
    # decomposes into surfaced plus left-out contributions.
    x_plus = base + amplitude * concept / concept.norm()
    dropped_mask = sae.encode(x_plus) <= 0
    decodability_dropped = concept_decodability(
        sae, base, concept, amplitude, latent_mask=dropped_mask
    )
    assert metrics["recovery_gap"] == pytest.approx(
        decodability_dropped.mean().item(), rel=1e-4, abs=1e-5
    )
    assert metrics["concept_decodability_full"] == pytest.approx(
        metrics["concept_decodability_surfaced"] + decodability_dropped.mean().item(),
        rel=1e-4,
        abs=1e-5,
    )


def test_input_scope_reference_and_probe_agree_when_in_distribution():
    cfg = build_topk_sae_cfg(k=16)
    sae = TopKSAE(cfg)
    random_params(sae)
    reference = torch.randn(4096, 64)
    metrics = get_input_scope_metrics(sae, torch.randn(4096, 64), reference)
    # an in-distribution probe mostly passes the floor, and its mean error
    # matches the reference, while an off-manifold probe is flagged.
    assert metrics["input_scope_fraction_in_scope"] >= 0.9
    assert metrics["input_scope_rel_err_mean"] == pytest.approx(
        metrics["input_scope_reference_mean"], rel=0.1
    )
    off_manifold = get_input_scope_metrics(sae, torch.randn(4096, 64) * 100, reference)
    assert off_manifold["input_scope_fraction_in_scope"] <= 0.5


def test_trustworthiness_metrics_reject_invalid_inputs():
    sae = identity_topk_sae(k=4)
    base = torch.zeros(2, 8)
    concept = torch.ones(8)
    with pytest.raises(ValueError):
        concept_decodability(sae, base, torch.zeros(8), amplitude=1.0)
    with pytest.raises(ValueError):
        concept_decodability(sae, base, torch.ones(2, 8), amplitude=1.0)
    with pytest.raises(ValueError):
        concept_decodability(sae, base, concept, amplitude=0.0)
    with pytest.raises(ValueError):
        get_recovery_gap_metrics(sae, base, concept, amplitude=1.0, n_random_sets=0)
