from pathlib import Path

import pytest
import torch

from sae_lens.registry import get_sae_class, get_sae_training_class
from sae_lens.saes.sae import SAE, TrainStepInput
from sae_lens.saes.topk_sae import TopKSAE, TopKSAEConfig
from sae_lens.saes.tree_topk_sae import (
    TreeTopKTrainingSAE,
    TreeTopKTrainingSAEConfig,
    calculate_sibling_proximity_loss,
)
from tests.helpers import assert_close, random_params


def test_sibling_proximity_loss_depends_on_leaf_arrangement():
    # With d_sae=4 leaves [x1, x2, x3, x4] the loss is
    # ((x1-x2)^2 + (x3-x4)^2 + ((x1+x2)/2 - (x3+x4)/2)^2) / 3, so swapping the
    # middle two leaves must change it: the orthonormal-Haar variant, which by
    # Parseval equals the arrangement-independent profile spread, would score
    # both orderings equally and cannot organize a tree.
    loss = calculate_sibling_proximity_loss(torch.tensor([[4.0, 0.0, 1.0, 0.0]]))
    assert loss.item() == pytest.approx((16.0 + 1.0 + 2.25) / 3.0)
    permuted = calculate_sibling_proximity_loss(torch.tensor([[4.0, 1.0, 0.0, 0.0]]))
    assert permuted.item() == pytest.approx((9.0 + 0.0 + 6.25) / 3.0)


def test_sibling_proximity_loss_hand_computed_values():
    # One active atom in a group of 4: the finest level contributes
    # (1 - 0)^2 and the root level ((1+0)/2 - (0+0)/2)^2 = 0.25, so the mean
    # over the 3 sibling comparisons is (1 + 0.25) / 3.
    assert calculate_sibling_proximity_loss(
        torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    ).item() == pytest.approx(1.25 / 3.0)

    # A single sibling pair only has the finest comparison: (3 - 1)^2.
    loss = calculate_sibling_proximity_loss(torch.tensor([[3.0, 1.0]])).item()
    assert loss == pytest.approx(4.0)

    # The batch dimension is averaged: both rows have sibling difference 2.
    loss = calculate_sibling_proximity_loss(
        torch.tensor([[3.0, 1.0], [1.0, 3.0]])
    ).item()
    assert loss == pytest.approx(4.0)

    # Identical activation profiles across all atoms have no detail energy.
    assert calculate_sibling_proximity_loss(torch.ones(10, 8)).item() == pytest.approx(
        0.0, abs=1e-6
    )


def test_sibling_proximity_loss_gradient_matches_closed_form():
    # For d_sae=4 the loss is mean over the batch of
    # (x1-x2)^2 + (x3-x4)^2 + c^2 with c = (x1+x2)/2 - (x3+x4)/2, so with B the
    # batch size:
    #   dL/d(x1, x2) = (2 * (x1-x2) + c, -2 * (x1-x2) + c) / (3B) etc.
    acts = torch.rand(400, 4)
    acts.requires_grad_(True)
    loss = calculate_sibling_proximity_loss(acts)
    loss.backward()
    fine_left = acts[:, 0] - acts[:, 1]
    fine_right = acts[:, 2] - acts[:, 3]
    c = (acts[:, 0] + acts[:, 1]) / 2 - (acts[:, 2] + acts[:, 3]) / 2
    expected = torch.stack(
        [
            2 * fine_left + c,
            -2 * fine_left + c,
            2 * fine_right - c,
            -2 * fine_right - c,
        ],
        dim=-1,
    ) / (3 * acts.shape[0])
    assert_close(acts.grad, expected)


def _calculate_proximity_loss_at_step(
    sae: TreeTopKTrainingSAE, feature_acts: torch.Tensor, n_training_steps: int
) -> float:
    losses = sae.calculate_aux_loss(
        step_input=TrainStepInput(
            sae_in=torch.zeros(feature_acts.shape[0], sae.cfg.d_in),
            coefficients={},
            dead_neuron_mask=None,
            n_training_steps=n_training_steps,
            is_logging_step=False,
        ),
        feature_acts=feature_acts,
        hidden_pre=feature_acts,
        sae_out=feature_acts,
    )
    return losses["sibling_proximity_loss"].item()


def test_calculate_aux_loss_reverse_anneals_proximity_weight_to_zero():
    cfg = TreeTopKTrainingSAEConfig(
        d_in=8,
        d_sae=16,
        k=4,
        proximity_loss_coefficient=2.0,
        proximity_loss_steps=100,
    )
    sae = TreeTopKTrainingSAE(cfg)
    random_params(sae)
    feature_acts = torch.rand(32, cfg.d_sae)
    unweighted = calculate_sibling_proximity_loss(feature_acts).item()

    assert _calculate_proximity_loss_at_step(sae, feature_acts, 0) == pytest.approx(
        2.0 * unweighted, rel=1e-5
    )
    assert _calculate_proximity_loss_at_step(sae, feature_acts, 50) == pytest.approx(
        1.0 * unweighted, rel=1e-5
    )
    # the weight is exactly zero at (and after) the end of the anneal horizon,
    # so the final objective is plain reconstruction.
    assert _calculate_proximity_loss_at_step(sae, feature_acts, 100) == pytest.approx(
        0.0, abs=1e-7
    )
    assert _calculate_proximity_loss_at_step(sae, feature_acts, 250) == pytest.approx(
        0.0, abs=1e-7
    )


def test_proximity_loss_is_disabled_when_steps_not_positive():
    cfg = TreeTopKTrainingSAEConfig(d_in=8, d_sae=16, k=4)
    sae = TreeTopKTrainingSAE(cfg)
    random_params(sae)
    feature_acts = torch.rand(32, cfg.d_sae)

    assert _calculate_proximity_loss_at_step(sae, feature_acts, 0) == pytest.approx(
        0.0, abs=1e-7
    )


def test_training_forward_pass_adds_sibling_proximity_loss_to_total():
    cfg = TreeTopKTrainingSAEConfig(
        d_in=8, d_sae=16, k=4, proximity_loss_coefficient=1.0, proximity_loss_steps=1000
    )
    sae = TreeTopKTrainingSAE(cfg)
    random_params(sae)
    sae_in = torch.randn(32, cfg.d_in)

    output = sae.training_forward_pass(
        step_input=TrainStepInput(
            sae_in=sae_in,
            coefficients={},
            dead_neuron_mask=None,
            n_training_steps=0,
            is_logging_step=False,
        ),
    )

    assert set(output.losses) == {
        "mse_loss",
        "auxiliary_reconstruction_loss",
        "sibling_proximity_loss",
    }
    assert output.losses["sibling_proximity_loss"].item() == pytest.approx(
        calculate_sibling_proximity_loss(torch.relu(output.hidden_pre)).item(),
        rel=1e-5,
    )
    expected_total = (
        output.losses["mse_loss"]
        + output.losses["auxiliary_reconstruction_loss"]
        + output.losses["sibling_proximity_loss"]
    )
    assert output.loss.item() == pytest.approx(expected_total.item(), rel=1e-5)


def test_tree_topk_training_sae_saves_as_plain_topk_sae(tmp_path: Path):
    cfg = TreeTopKTrainingSAEConfig(d_in=8, d_sae=16, k=4)
    sae = TreeTopKTrainingSAE(cfg)
    random_params(sae)

    sae.save_inference_model(str(tmp_path))

    inference_sae = SAE.load_from_disk(str(tmp_path), device="cpu")
    assert isinstance(inference_sae, TopKSAE)
    assert inference_sae.cfg.k == cfg.k

    sae_in = torch.randn(16, cfg.d_in)
    training_acts, _ = sae.encode_with_hidden_pre(sae_in)
    assert_close(training_acts, inference_sae.encode(sae_in), rtol=1e-4, atol=1e-4)
    assert_close(
        sae.decode(training_acts),
        inference_sae.decode(inference_sae.encode(sae_in)),
        rtol=1e-4,
        atol=1e-4,
    )


def test_tree_topk_architecture_registers_plain_topk_inference_classes():
    sae_class, config_class = get_sae_class("tree_topk")
    assert sae_class is TopKSAE
    assert config_class is TopKSAEConfig
    training_class, training_config_class = get_sae_training_class("tree_topk")
    assert training_class is TreeTopKTrainingSAE
    assert training_config_class is TreeTopKTrainingSAEConfig

    inference_cfg = TreeTopKTrainingSAEConfig(
        d_in=8, d_sae=16, proximity_loss_coefficient=3.0, proximity_loss_steps=100
    ).get_inference_sae_cfg_dict()
    assert inference_cfg["architecture"] == "topk"
    assert "proximity_loss_coefficient" not in inference_cfg


def test_tree_topk_config_rejects_non_power_of_two_d_sae():
    with pytest.raises(ValueError, match="power of 2"):
        TreeTopKTrainingSAE(TreeTopKTrainingSAEConfig(d_in=8, d_sae=12, k=4))
