import warnings
from pathlib import Path
from typing import Any

import pytest
import torch

from sae_lens.config import SAETrainerConfig
from sae_lens.registry import get_sae_training_class
from sae_lens.saes.batchtopk_sae import BatchTopKTrainingSAE
from sae_lens.saes.jumprelu_sae import JumpReLUSAE
from sae_lens.saes.mutual_feature_sae import (
    MutualFeatureBatchTopKTrainingSAE,
    MutualFeatureBatchTopKTrainingSAEConfig,
    mean_max_cosine_similarity,
)
from sae_lens.saes.sae import SAE, TrainCoefficientConfig, TrainStepInput
from sae_lens.training.multi_sae_trainer import MultiSAETrainer
from sae_lens.training.sae_trainer import SAETrainer
from tests.helpers import assert_close, random_params


def build_mfr_cfg(**kwargs: Any) -> MutualFeatureBatchTopKTrainingSAEConfig:
    defaults: dict[str, Any] = {
        "d_in": 8,
        "d_sae": 16,
        "k": 4,
        "dtype": "float32",
        "device": "cpu",
        "normalize_activations": "none",
        "decoder_init_norm": 0.1,
        "apply_b_dec_to_input": False,
        "mfr_warm_up_steps": 0,
    }
    return MutualFeatureBatchTopKTrainingSAEConfig(**{**defaults, **kwargs})


def build_step_input(sae_in: torch.Tensor) -> TrainStepInput:
    return TrainStepInput(
        sae_in=sae_in,
        coefficients={},
        dead_neuron_mask=None,
        n_training_steps=0,
        is_logging_step=False,
    )


def test_mutual_feature_batchtopk_is_registered_as_a_training_architecture():
    sae_class, cfg_class = get_sae_training_class("mutual_feature_batchtopk")
    assert sae_class is MutualFeatureBatchTopKTrainingSAE
    assert cfg_class is MutualFeatureBatchTopKTrainingSAEConfig


def test_mean_max_cosine_similarity_hand_computed_values():
    directions = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    targets = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    # rows of directions match themselves, themselves, and the diagonal at cos(45deg)
    assert mean_max_cosine_similarity(directions, targets).item() == pytest.approx(
        (1.0 + 1.0 + 0.5**0.5) / 3.0
    )
    # every row of targets matches itself exactly, so MMCS is 1 in this direction
    assert mean_max_cosine_similarity(targets, directions).item() == pytest.approx(1.0)


def test_mean_max_cosine_similarity_identical_directions_and_size_mismatch():
    directions = torch.randn(6, 5, requires_grad=True)
    assert mean_max_cosine_similarity(directions, directions).item() == pytest.approx(
        1.0
    )
    # fewer targets than directions still yields a well-defined mean over rows
    smaller = torch.randn(3, 5)
    mmcs = mean_max_cosine_similarity(directions, smaller)
    assert 0.0 < mmcs.item() <= 1.0
    mmcs.backward()
    assert directions.grad is not None
    assert torch.isfinite(directions.grad).all()


def test_mfr_loss_matches_manual_mmcs_computation():
    sae_a = MutualFeatureBatchTopKTrainingSAE(
        build_mfr_cfg(mfr_ensemble="manual", mfr_coefficient=3.0)
    )
    sae_b = MutualFeatureBatchTopKTrainingSAE(
        build_mfr_cfg(mfr_ensemble="manual", mfr_coefficient=3.0)
    )
    random_params(sae_a)
    random_params(sae_b)

    output = sae_a.training_forward_pass(build_step_input(torch.randn(10, 8)))

    mmcs = mean_max_cosine_similarity(sae_a.W_dec, sae_b.W_dec)
    assert output.losses["mfr_loss"].item() == pytest.approx((3.0 * (1 - mmcs)).item())
    assert output.metrics["mfr_mmcs"].item() == pytest.approx(mmcs.item())
    expected_total = (
        output.losses["mse_loss"]
        + output.losses["auxiliary_reconstruction_loss"]
        + output.losses["mfr_loss"]
    )
    assert output.loss.item() == pytest.approx(expected_total.item())


def test_mfr_loss_uses_scheduled_coefficient_from_step_input():
    sae_a = MutualFeatureBatchTopKTrainingSAE(
        build_mfr_cfg(mfr_ensemble="scheduled", mfr_coefficient=3.0)
    )
    sae_b = MutualFeatureBatchTopKTrainingSAE(
        build_mfr_cfg(mfr_ensemble="scheduled", mfr_coefficient=3.0)
    )
    random_params(sae_a)
    random_params(sae_b)

    step_input = TrainStepInput(
        sae_in=torch.randn(10, 8),
        coefficients={"mfr_coefficient": 0.5},
        dead_neuron_mask=None,
        n_training_steps=0,
        is_logging_step=False,
    )
    output = sae_a.training_forward_pass(step_input)

    expected = 0.5 * (1 - mean_max_cosine_similarity(sae_a.W_dec, sae_b.W_dec))
    assert output.losses["mfr_loss"].item() == pytest.approx(expected.item())


def test_mfr_loss_gradients_flow_into_own_decoder_only():
    sae_a = MutualFeatureBatchTopKTrainingSAE(build_mfr_cfg(mfr_ensemble="grads"))
    sae_b = MutualFeatureBatchTopKTrainingSAE(build_mfr_cfg(mfr_ensemble="grads"))
    random_params(sae_a)
    random_params(sae_b)

    output = sae_a.training_forward_pass(build_step_input(torch.randn(10, 8)))
    output.losses["mfr_loss"].backward()

    assert sae_a.W_dec.grad is not None
    assert sae_a.W_dec.grad.abs().sum().item() > 0
    assert sae_b.W_dec.grad is None


def test_mfr_loss_is_zero_without_ensemble_name():
    sae = MutualFeatureBatchTopKTrainingSAE(build_mfr_cfg(mfr_ensemble=None))
    random_params(sae)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        output = sae.training_forward_pass(build_step_input(torch.randn(10, 8)))

    assert output.losses["mfr_loss"].item() == pytest.approx(0.0)
    assert "mfr_mmcs" not in output.metrics
    assert not [w for w in caught if "no other SAEs" in str(w.message)]


def test_mfr_loss_is_zero_and_warns_when_ensemble_has_no_peers():
    sae = MutualFeatureBatchTopKTrainingSAE(build_mfr_cfg(mfr_ensemble="lonely"))
    random_params(sae)

    with pytest.warns(UserWarning, match="no other SAEs"):
        output = sae.training_forward_pass(build_step_input(torch.randn(10, 8)))

    assert output.losses["mfr_loss"].item() == pytest.approx(0.0)
    assert "mfr_mmcs" not in output.metrics


def test_different_ensemble_names_do_not_interact():
    sae_a = MutualFeatureBatchTopKTrainingSAE(build_mfr_cfg(mfr_ensemble="mix-a"))
    sae_b = MutualFeatureBatchTopKTrainingSAE(build_mfr_cfg(mfr_ensemble="mix-b"))
    random_params(sae_a)
    random_params(sae_b)

    output = sae_a.training_forward_pass(build_step_input(torch.randn(10, 8)))

    # sae_b is alive but in another ensemble, so sae_a still has no peers
    assert output.losses["mfr_loss"].item() == pytest.approx(0.0)


def test_mfr_loss_raises_on_d_in_mismatch_within_ensemble():
    sae_a = MutualFeatureBatchTopKTrainingSAE(
        build_mfr_cfg(d_in=8, mfr_ensemble="mismatch")
    )
    sae_b = MutualFeatureBatchTopKTrainingSAE(
        build_mfr_cfg(d_in=10, mfr_ensemble="mismatch")
    )
    random_params(sae_a)
    random_params(sae_b)

    with pytest.raises(ValueError, match="d_in"):
        sae_a.training_forward_pass(build_step_input(torch.randn(10, 8)))


def test_matches_batchtopk_when_mfr_disabled():
    cfg = build_mfr_cfg(mfr_ensemble=None)
    mfr_sae = MutualFeatureBatchTopKTrainingSAE(cfg)
    random_params(mfr_sae)
    batchtopk_sae = BatchTopKTrainingSAE(cfg)
    batchtopk_sae.load_state_dict(mfr_sae.state_dict())

    step_input = build_step_input(torch.randn(10, 8))
    mfr_output = mfr_sae.training_forward_pass(step_input)
    batchtopk_output = batchtopk_sae.training_forward_pass(step_input)

    assert mfr_output.losses["mfr_loss"].item() == pytest.approx(0.0)
    assert_close(mfr_output.losses["mse_loss"], batchtopk_output.losses["mse_loss"])
    assert_close(mfr_output.sae_out, batchtopk_output.sae_out)
    assert_close(mfr_output.feature_acts, batchtopk_output.feature_acts)
    assert_close(mfr_output.loss, batchtopk_output.loss)


def test_sae_trainer_schedules_mfr_coefficient_warmup():
    trainer_cfg = SAETrainerConfig(
        total_training_samples=1000,
        train_batch_size_samples=10,
        lr=1e-3,
        lr_end=1e-4,
    )
    warming_sae = MutualFeatureBatchTopKTrainingSAE(
        build_mfr_cfg(mfr_ensemble=None, mfr_coefficient=2.5, mfr_warm_up_steps=10)
    )
    warming_trainer = SAETrainer(
        cfg=trainer_cfg, sae=warming_sae, data_provider=iter(())
    )
    # linear warmup starts from zero
    assert warming_trainer.get_coefficients()["mfr_coefficient"] == pytest.approx(0.0)

    full_sae = MutualFeatureBatchTopKTrainingSAE(
        build_mfr_cfg(mfr_ensemble=None, mfr_coefficient=2.5, mfr_warm_up_steps=0)
    )
    full_trainer = SAETrainer(cfg=trainer_cfg, sae=full_sae, data_provider=iter(()))
    assert full_trainer.get_coefficients()["mfr_coefficient"] == pytest.approx(2.5)

    assert warming_sae.get_coefficients()["mfr_coefficient"] == TrainCoefficientConfig(
        value=2.5, warm_up_steps=10
    )


def test_multi_sae_trainer_lockstep_training_aligns_ensemble_features():
    d_in, d_sae, batch_size, n_steps = 16, 32, 64, 400

    def build_pair(
        ensemble: str | None,
    ) -> dict[str, MutualFeatureBatchTopKTrainingSAE]:
        return {
            "a": MutualFeatureBatchTopKTrainingSAE(
                build_mfr_cfg(
                    d_in=d_in,
                    d_sae=d_sae,
                    mfr_ensemble=ensemble,
                    mfr_coefficient=3.0,
                )
            ),
            "b": MutualFeatureBatchTopKTrainingSAE(
                build_mfr_cfg(
                    d_in=d_in,
                    d_sae=d_sae,
                    mfr_ensemble=ensemble,
                    mfr_coefficient=3.0,
                )
            ),
        }

    def train_and_measure(ensemble: str | None) -> tuple[float, float]:
        saes = build_pair(ensemble)
        initial = mean_max_cosine_similarity(saes["a"].W_dec, saes["b"].W_dec).item()
        cfg = SAETrainerConfig(
            total_training_samples=n_steps * batch_size,
            train_batch_size_samples=batch_size,
            lr=1e-3,
            lr_end=1e-4,
            feature_sampling_window=n_steps * 10,
            dead_feature_window=n_steps * 10,
        )
        data_provider = iter(
            [{"hook": torch.randn(batch_size, d_in) * 2} for _ in range(n_steps)]
        )
        trainer = MultiSAETrainer(
            cfg=cfg,
            saes=saes,
            hook_names={"a": "hook", "b": "hook"},
            data_provider=data_provider,
        )
        trainer.fit()
        final = mean_max_cosine_similarity(saes["a"].W_dec, saes["b"].W_dec).item()
        return initial, final

    mfr_initial, mfr_final = train_and_measure("lockstep")
    control_initial, control_final = train_and_measure(None)

    # the MFR ensemble converges on shared feature directions
    assert mfr_final > mfr_initial + 0.15
    # and aligns far more than the identical setup without the coupling
    assert (mfr_final - mfr_initial) > (control_final - control_initial) + 0.15


def test_save_and_load_inference_sae(tmp_path: Path):
    # d_in=64 / d_sae=256 / k=10 (as in the BatchTopK save/load test) keeps
    # the topk cut well separated from neighbouring activations, so the
    # learned threshold does not sit on a knife edge at the batch boundary
    sae = MutualFeatureBatchTopKTrainingSAE(
        build_mfr_cfg(
            d_in=64, d_sae=256, k=10, topk_threshold_lr=0.02, mfr_ensemble=None
        )
    )
    random_params(sae)
    sae_in = torch.randn(30, sae.cfg.d_in)
    step_input = build_step_input(sae_in)
    # run test data through repeatedly so the topk threshold ema converges
    for _ in range(500):
        sae.training_forward_pass(step_input)

    model_path = str(tmp_path)
    sae.save_inference_model(model_path)
    inference_sae = SAE.load_from_disk(model_path, device="cpu")

    assert isinstance(inference_sae, JumpReLUSAE)
    assert not hasattr(inference_sae.cfg, "mfr_ensemble")

    training_feature_acts, _ = sae.encode_with_hidden_pre(sae_in)
    inference_feature_acts = inference_sae.encode(sae_in)
    assert_close(training_feature_acts, inference_feature_acts)
    assert_close(
        sae.decode(training_feature_acts), inference_sae.decode(inference_feature_acts)
    )
    assert_close(sae(sae_in), inference_sae(sae_in))
