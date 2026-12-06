from typing import Any

import pytest
import torch

from sae_lens.registry import (
    get_sae_training_class,
    register_sae_training_class,
)
from sae_lens.saes.sae import TrainStepInput
from sae_lens.training.sparse_code_consistency import (
    SparseCodingConsistencyTrainingSAE,
    SparseCodingConsistencyTrainingSAEConfig,
    atom_similarity_penalty,
    refit_sparse_codes,
)

register_sae_training_class(
    "sparse_code_consistency",
    SparseCodingConsistencyTrainingSAE,
    SparseCodingConsistencyTrainingSAEConfig,
)


def build_sparse_code_consistency_cfg(
    **kwargs: Any,
) -> SparseCodingConsistencyTrainingSAEConfig:
    defaults: dict[str, Any] = {
        "d_in": 8,
        "d_sae": 8,
        "dtype": "float32",
        "device": "cpu",
        "apply_b_dec_to_input": True,
        "decoder_init_norm": 1.0,
        "residual_threshold": 1e-8,
    }
    return SparseCodingConsistencyTrainingSAEConfig(**{**defaults, **kwargs})


def make_train_step_input(sae_in: torch.Tensor) -> TrainStepInput:
    return TrainStepInput(
        sae_in=sae_in,
        coefficients={},
        dead_neuron_mask=None,
        n_training_steps=0,
        is_logging_step=False,
    )


def test_atom_similarity_penalty_matches_hand_computed_value():
    W_dec = torch.tensor([[1.0, 0.0], [0.96, 0.28], [0.0, 1.0]])
    # atoms 0 and 1 have cosine similarity 0.96; atom 2 is orthogonal to both
    feature_acts = torch.tensor([[1.0, 2.0, 0.0], [3.0, 0.0, 1.0]])
    loss = atom_similarity_penalty(feature_acts, W_dec, margin=0.9)
    # only the (0, 1) and (1, 0) co-active pairs exceed the margin
    assert loss.item() == pytest.approx(0.06**2)


def test_atom_similarity_penalty_ignores_duplicate_atoms_that_never_fire_together():
    W_dec = torch.tensor([[1.0, 0.0], [0.96, 0.28], [0.0, 1.0]])
    feature_acts = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    loss = atom_similarity_penalty(feature_acts, W_dec, margin=0.9)
    assert loss.item() == pytest.approx(0.0)


def test_atom_similarity_penalty_gradient_pushes_duplicate_atoms_apart():
    W_dec = torch.tensor([[1.0, 0.0], [0.96, 0.28], [0.0, 1.0]], requires_grad=True)
    feature_acts = torch.tensor([[1.0, 2.0, 0.0]])
    loss = atom_similarity_penalty(feature_acts, W_dec, margin=0.9)
    loss.backward()
    assert W_dec.grad is not None
    # atom 2 is inactive in the batch, so it receives no gradient
    assert torch.equal(W_dec.grad[2], torch.zeros(2))
    with torch.no_grad():
        stepped = W_dec - 0.5 * W_dec.grad
    new_loss = atom_similarity_penalty(feature_acts, stepped, margin=0.9)
    assert new_loss.item() < loss.item()


def test_refit_sparse_codes_corrects_magnitude_bias_on_orthogonal_dictionary():
    d_sae = d_in = 8
    W_dec = torch.empty(d_sae, d_in)
    torch.nn.init.orthogonal_(W_dec)
    true_feats = (torch.randn(64, d_sae) - 0.25).relu()
    sae_in = true_feats @ W_dec
    shrunk_acts = 0.5 * true_feats
    refit_acts = refit_sparse_codes(sae_in, shrunk_acts, W_dec, n_steps=5)
    # a projected-gradient step recovers the least-squares magnitudes exactly
    # for an orthogonal dictionary
    assert torch.allclose(refit_acts, true_feats, rtol=1e-4, atol=1e-5)
    # refitting must not change which atoms are active
    assert torch.equal(refit_acts > 0, true_feats > 0)


def test_calculate_aux_loss_trains_dictionary_on_refitted_codes():
    sae = SparseCodingConsistencyTrainingSAE(
        build_sparse_code_consistency_cfg(d_in=4, d_sae=4, apply_b_dec_to_input=False)
    )
    torch.nn.init.orthogonal_(sae.W_dec)
    feats = (torch.randn(16, 4) - 0.25).relu()
    sae_in = feats @ sae.W_dec
    shrunk_acts = 0.5 * feats
    losses = sae.calculate_aux_loss(
        step_input=make_train_step_input(sae_in),
        feature_acts=shrunk_acts,
        hidden_pre=torch.zeros_like(shrunk_acts),
        sae_out=sae_in,
    )
    # the dictionary is trained against the refitted codes (exact least-squares
    # magnitudes), not the magnitude-biased encoder pass
    assert losses["sparse_code_refit_loss"].item() == pytest.approx(0.0, abs=1e-5)
    # orthogonal atoms cannot violate the similarity margin
    assert losses["atom_similarity_loss"].item() == pytest.approx(0.0, abs=1e-6)


def test_training_forward_pass_adds_consistency_losses_to_total_loss():
    sae = SparseCodingConsistencyTrainingSAE(build_sparse_code_consistency_cfg())
    torch.nn.init.orthogonal_(sae.W_dec)
    sae.b_dec.data = torch.randn_like(sae.b_dec)
    true_feats = (torch.randn(32, 8) - 0.25).relu()
    sae_in = true_feats @ sae.W_dec + sae.b_dec
    output = sae.training_forward_pass(make_train_step_input(sae_in))
    assert set(output.losses) == {
        "mse_loss",
        "sparse_code_refit_loss",
        "atom_similarity_loss",
    }
    expected_total = (
        output.losses["mse_loss"]
        + output.losses["sparse_code_refit_loss"]
        + output.losses["atom_similarity_loss"]
    )
    assert output.loss.item() == pytest.approx(expected_total.item())
    # the encoder recovers the true coefficients exactly, so reconstructing
    # from their refit is also exact
    assert output.losses["sparse_code_refit_loss"].item() == pytest.approx(
        0.0, abs=1e-4
    )
    output.loss.backward()
    assert sae.W_dec.grad is not None
    assert sae.b_dec.grad is not None


def test_registered_training_class_is_dispatched_by_the_registry():
    sae_class, config_class = get_sae_training_class("sparse_code_consistency")
    assert sae_class is SparseCodingConsistencyTrainingSAE
    assert config_class is SparseCodingConsistencyTrainingSAEConfig


def test_trained_model_encodes_as_matching_pursuit_at_inference():
    cfg = build_sparse_code_consistency_cfg()
    assert cfg.get_inference_config_class().architecture() == "matching_pursuit"
    assert set(cfg.get_training_architecture_details()) == {
        "decoder_init_norm",
        "atom_similarity_margin",
        "atom_similarity_coefficient",
        "refit_steps",
        "refit_loss_coefficient",
    }
