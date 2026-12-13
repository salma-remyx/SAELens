import pytest
import torch

from sae_lens.saes.batchtopk_sae import BatchTopKTrainingSAE
from sae_lens.saes.sae import TrainStepInput
from sae_lens.saes.topk_sae import TopKTrainingSAE
from sae_lens.saes.tree_proximity import (
    haar_sibling_proximity_loss,
    tree_proximity_weight,
)
from tests.helpers import (
    build_batchtopk_sae_training_cfg,
    build_topk_sae_training_cfg,
    random_params,
)


def test_haar_sibling_proximity_loss_matches_hand_computed_values():
    # one level: (1 - 3)^2 normalized by (2 - 1) * 1
    assert haar_sibling_proximity_loss(torch.tensor([[1.0, 3.0]])) == pytest.approx(4.0)
    # leaf level: (1-3)^2 + (5-7)^2 = 8, root level: (2 - 6)^2 = 16, over (4 - 1) * 1
    assert haar_sibling_proximity_loss(
        torch.tensor([[1.0, 3.0, 5.0, 7.0]])
    ) == pytest.approx(8.0)
    # batch of two: (4 + 16) / ((2 - 1) * 2)
    assert haar_sibling_proximity_loss(
        torch.tensor([[1.0, 3.0], [5.0, 1.0]])
    ) == pytest.approx(10.0)
    # non-power-of-two width: leaf level 1 + 1 + 1, first pair-mean level 4, over (6 - 1) * 1
    assert haar_sibling_proximity_loss(
        torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])
    ) == pytest.approx(1.4)


def test_haar_sibling_proximity_loss_prefers_sibling_aligned_atoms():
    # sibling atoms with identical activation profiles incur no loss
    assert (
        haar_sibling_proximity_loss(torch.tensor([[5.0, 5.0], [2.0, 2.0]])).item()
        == 0.0
    )
    # same multiset of values, but the tree-aligned arrangement has lower loss
    # than the deranged one, so the loss measures index arrangement, not scale
    tree_aligned = torch.tensor([[1.0, 3.0, 5.0, 7.0]])
    deranged = torch.tensor([[1.0, 5.0, 3.0, 7.0]])
    assert haar_sibling_proximity_loss(tree_aligned) == pytest.approx(8.0)
    assert haar_sibling_proximity_loss(deranged) == pytest.approx(12.0)

    # pairs of atoms sharing a concept profile beat splitting them across the tree:
    # 32 concept profiles, each repeated over a sibling pair of 64 atoms
    concept = ((torch.arange(64).unsqueeze(1) + 3 * torch.arange(32)) % 7) + 1.0
    paired = concept.repeat_interleave(2, dim=1)
    interleave = torch.cat([torch.arange(0, 64, 2), torch.arange(1, 64, 2)])
    split = paired[:, interleave]
    assert haar_sibling_proximity_loss(paired) < haar_sibling_proximity_loss(split)


def test_tree_proximity_weight_anneals_to_exactly_zero():
    assert tree_proximity_weight(0, 10) == 1.0
    assert tree_proximity_weight(5, 10) == 0.5
    assert tree_proximity_weight(10, 10) == 0.0
    assert tree_proximity_weight(11, 10) == 0.0


def test_TopKTrainingSAE_tree_proximity_loss_wiring():
    cfg = build_topk_sae_training_cfg(
        d_sae=64,
        k=8,
        rescale_acts_by_decoder_norm=False,
        tree_proximity_coefficient=4.0,
        tree_proximity_anneal_steps=100,
    )
    sae = TopKTrainingSAE(cfg)
    random_params(sae)
    x = torch.randn(32, sae.cfg.d_in)

    with torch.no_grad():
        hidden_pre = sae.process_sae_in(x) @ sae.W_enc + sae.b_enc
        expected_raw = haar_sibling_proximity_loss(hidden_pre.relu())

    for n_training_steps, weight in [(0, 1.0), (25, 0.75)]:
        with torch.no_grad():
            output = sae.training_forward_pass(
                TrainStepInput(
                    sae_in=x,
                    dead_neuron_mask=None,
                    coefficients={},
                    n_training_steps=n_training_steps,
                    is_logging_step=False,
                ),
            )
        assert output.losses["tree_proximity_loss"] == pytest.approx(
            4.0 * weight * expected_raw, rel=1e-5
        )

    # past the anneal horizon the training objective is plain reconstruction
    with torch.no_grad():
        output = sae.training_forward_pass(
            TrainStepInput(
                sae_in=x,
                dead_neuron_mask=None,
                coefficients={},
                n_training_steps=100,
                is_logging_step=False,
            ),
        )
    assert output.losses["tree_proximity_loss"].item() == 0.0

    # the loss must reach the encoder weights
    output = sae.training_forward_pass(
        TrainStepInput(
            sae_in=x,
            dead_neuron_mask=None,
            coefficients={},
            n_training_steps=0,
            is_logging_step=False,
        ),
    )
    output.losses["tree_proximity_loss"].backward()
    assert sae.W_enc.grad is not None
    assert sae.W_enc.grad.abs().sum() > 0


def test_TopKTrainingSAE_tree_proximity_disabled_by_default():
    sae = TopKTrainingSAE(build_topk_sae_training_cfg())
    random_params(sae)
    with torch.no_grad():
        output = sae.training_forward_pass(
            TrainStepInput(
                sae_in=torch.randn(16, sae.cfg.d_in),
                dead_neuron_mask=None,
                coefficients={},
                n_training_steps=0,
                is_logging_step=False,
            ),
        )
    assert "tree_proximity_loss" not in output.losses


def test_BatchTopKTrainingSAE_inherits_tree_proximity_loss():
    sae = BatchTopKTrainingSAE(
        build_batchtopk_sae_training_cfg(
            d_sae=64,
            k=8,
            tree_proximity_coefficient=4.0,
            tree_proximity_anneal_steps=100,
        )
    )
    random_params(sae)
    with torch.no_grad():
        output = sae.training_forward_pass(
            TrainStepInput(
                sae_in=torch.randn(32, sae.cfg.d_in),
                dead_neuron_mask=None,
                coefficients={},
                n_training_steps=0,
                is_logging_step=False,
            ),
        )
    assert output.losses["tree_proximity_loss"].item() > 0


def test_TopKTrainingSAEConfig_tree_proximity_validation():
    with pytest.raises(ValueError, match="tree_proximity_anneal_steps must be set"):
        build_topk_sae_training_cfg(tree_proximity_coefficient=4.0)
    with pytest.raises(ValueError, match="tree_proximity_anneal_steps must be positive"):
        build_topk_sae_training_cfg(
            tree_proximity_coefficient=4.0, tree_proximity_anneal_steps=0
        )
