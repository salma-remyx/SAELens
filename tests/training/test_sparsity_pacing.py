from pathlib import Path
from typing import Any

import pytest
import torch

from sae_lens.config import SAETrainerConfig
from sae_lens.saes.jumprelu_sae import JumpReLUTrainingSAE
from sae_lens.saes.sae import TrainStepInput
from sae_lens.saes.standard_sae import StandardTrainingSAE
from sae_lens.training.optim import CoefficientScheduler
from sae_lens.training.sae_trainer import SAETrainer
from sae_lens.training.sparsity_pacing import (
    CurvaturePacedL0Scheduler,
    pace_l0_from_loss_curvature,
)
from tests.helpers import build_jumprelu_sae_training_cfg, build_sae_training_cfg

# Fixed controller inputs for the synthetic-feed tests: update every step,
# converge to a final coefficient of 0.4, steer toward 4 active features.
_FINAL_VALUE = 0.4
_TARGET_L0 = 4.0


def _new_scheduler(warm_up_ticks: int, **kwargs: Any) -> CurvaturePacedL0Scheduler:
    return CurvaturePacedL0Scheduler(
        _FINAL_VALUE,
        target_l0=_TARGET_L0,
        update_interval=1,
        warm_up_ticks=warm_up_ticks,
        **kwargs,
    )


def _feed(
    scheduler: CurvaturePacedL0Scheduler,
    losses: list[float],
    batch_l0: float | list[float],
) -> list[float]:
    """Observe each (loss, density) pair then step, returning the values."""
    if isinstance(batch_l0, float):
        batch_l0 = [batch_l0] * len(losses)
    values: list[float] = []
    for mse_loss, mean_active in zip(losses, batch_l0):
        scheduler.observe(mse_loss, mean_active)
        values.append(scheduler.step())
    return values


def _trainer_cfg() -> SAETrainerConfig:
    return SAETrainerConfig(
        total_training_samples=256,
        train_batch_size_samples=8,
        lr=1e-4,
        lr_end=1e-5,
        device="cpu",
    )


def _build_jumprelu_trainer() -> SAETrainer[Any, Any]:
    sae = JumpReLUTrainingSAE(build_jumprelu_sae_training_cfg())
    return SAETrainer(cfg=_trainer_cfg(), sae=sae, data_provider=iter(()))


def _build_standard_trainer() -> SAETrainer[Any, Any]:
    sae = StandardTrainingSAE(build_sae_training_cfg())
    return SAETrainer(cfg=_trainer_cfg(), sae=sae, data_provider=iter(()))


def test_step_holds_initial_value_without_observations() -> None:
    scheduler = _new_scheduler(2)
    values = [scheduler.step() for _ in range(12)]

    assert values == [pytest.approx(0.0)] * 12
    assert scheduler.ticks == 0
    assert scheduler.current_step == 12
    assert scheduler.value == pytest.approx(0.0)

    initialized = _new_scheduler(2, initial_value=0.1)
    values = [initialized.step() for _ in range(12)]
    assert values == [pytest.approx(0.1)] * 12


def test_flat_loss_advances_ramp_by_slow_steps_after_warm_up() -> None:
    scheduler = _new_scheduler(2, loss_ema_beta=0.0, density_ema_beta=0.0)
    _feed(scheduler, [1.0] * 7, _TARGET_L0)

    # baseline tick + 2 warm-up ticks, then 5 slow ticks of 0.01 each
    assert scheduler.ticks == 7
    assert scheduler.progress == pytest.approx(0.05)
    assert scheduler.paced_value == pytest.approx(0.05 * _FINAL_VALUE)
    assert scheduler.density_correction == pytest.approx(1.0)
    assert scheduler.value == pytest.approx(0.05 * _FINAL_VALUE)


def test_falling_curvature_advances_ramp_faster_than_flat() -> None:
    falling = _new_scheduler(1, loss_ema_beta=0.0, density_ema_beta=0.0)
    flat = _new_scheduler(1, loss_ema_beta=0.0, density_ema_beta=0.0)
    _feed(falling, [1.0, 0.2, 0.16, 0.144, 0.1368, 0.1329], _TARGET_L0)
    _feed(flat, [1.0] * 6, _TARGET_L0)

    # the falling run hits the fast step from the second advance on
    assert falling.progress == pytest.approx(0.01 + 4 * 0.02)
    assert flat.progress == pytest.approx(5 * 0.01)
    assert falling.paced_value > flat.paced_value


def test_curvature_spike_holds_the_ramp() -> None:
    scheduler = _new_scheduler(1, loss_ema_beta=0.0, density_ema_beta=0.0)
    _feed(scheduler, [1.0] * 5, _TARGET_L0)
    assert scheduler.progress == pytest.approx(0.04)

    # a sudden loss jump is a curvature spike: the ramp must hold
    _feed(scheduler, [5.0], _TARGET_L0)
    assert scheduler.progress == pytest.approx(0.04)

    # back on a flat trajectory the ramp resumes
    _feed(scheduler, [1.0], _TARGET_L0)
    assert scheduler.progress == pytest.approx(0.05)


def test_density_correction_law_strengthens_then_relaxes() -> None:
    scheduler = _new_scheduler(1, loss_ema_beta=0.0, density_ema_beta=0.0)
    _feed(scheduler, [1.0] * 6, 4 * _TARGET_L0)

    # denser than target: c_{k+1} = c_k^(1-beta) * raw^beta climbs toward 2
    assert scheduler.density_correction == pytest.approx(2 ** (1 - 0.3**5))

    # sparser than target relaxes the pursuit, inside the [0.5, 2] clip
    _feed(scheduler, [1.0], 0.25 * _TARGET_L0)
    expected = 2 ** (0.3 * (1 - 0.3**5) - 0.7)
    assert scheduler.density_correction == pytest.approx(expected)
    assert scheduler.density_correction < 1.0
    assert scheduler.density_correction >= 0.5


def test_warm_up_holds_zero_pressure_and_density_correction() -> None:
    scheduler = _new_scheduler(3, loss_ema_beta=0.0, density_ema_beta=0.0)
    _feed(scheduler, [1.0] * 3, 4 * _TARGET_L0)

    assert scheduler.paced_value == pytest.approx(0.0)
    assert scheduler.density_correction == pytest.approx(1.0)

    _feed(scheduler, [1.0], 4 * _TARGET_L0)
    assert scheduler.paced_value == pytest.approx(0.01 * _FINAL_VALUE)
    assert scheduler.density_correction == pytest.approx(2**0.7)
    assert scheduler.value == pytest.approx(0.01 * _FINAL_VALUE * 2**0.7)


def test_state_dict_round_trip_resumes_identically() -> None:
    scheduler = _new_scheduler(1, loss_ema_beta=0.0, density_ema_beta=0.0)
    _feed(scheduler, [1.0, 0.2, 0.16, 0.144, 0.1368], _TARGET_L0)

    resumed = _new_scheduler(1, loss_ema_beta=0.0, density_ema_beta=0.0)
    resumed.load_state_dict(scheduler.state_dict())
    assert resumed.state_dict() == scheduler.state_dict()

    continuation_losses = [0.1329, 0.13]
    original_values = _feed(scheduler, continuation_losses, _TARGET_L0)
    resumed_values = _feed(resumed, continuation_losses, _TARGET_L0)
    assert resumed_values == pytest.approx(original_values)
    assert resumed.state_dict() == scheduler.state_dict()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"final_value": 0.0, "target_l0": _TARGET_L0},
        {"final_value": _FINAL_VALUE, "target_l0": 0.0},
        {"final_value": _FINAL_VALUE, "target_l0": _TARGET_L0, "initial_value": 0.5},
        {"final_value": _FINAL_VALUE, "target_l0": _TARGET_L0, "update_interval": 0},
        {"final_value": _FINAL_VALUE, "target_l0": _TARGET_L0, "warm_up_ticks": 0},
        {
            "final_value": _FINAL_VALUE,
            "target_l0": _TARGET_L0,
            "density_correction_bounds": (1.1, 2.0),
        },
        {
            "final_value": _FINAL_VALUE,
            "target_l0": _TARGET_L0,
            "density_correction_bounds": (0.5, 0.9),
        },
        {"final_value": _FINAL_VALUE, "target_l0": _TARGET_L0, "loss_ema_beta": 1.0},
        {
            "final_value": _FINAL_VALUE,
            "target_l0": _TARGET_L0,
            "density_ema_beta": 1.0,
        },
    ],
)
def test_invalid_scheduler_configuration_raises(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        CurvaturePacedL0Scheduler(**kwargs)


def test_install_rejects_unsuitable_trainers() -> None:
    with pytest.raises(ValueError, match="l0"):
        pace_l0_from_loss_curvature(_build_standard_trainer(), target_l0=32.0)

    trainer = _build_jumprelu_trainer()
    pace_l0_from_loss_curvature(trainer, target_l0=32.0)
    with pytest.raises(ValueError, match="already"):
        pace_l0_from_loss_curvature(trainer, target_l0=32.0)


def test_install_drives_real_training_steps() -> None:
    trainer = _build_jumprelu_trainer()
    scheduler = pace_l0_from_loss_curvature(
        trainer, target_l0=32.0, update_interval=5, warm_up_ticks=2
    )
    assert trainer.coefficient_schedulers["l0"] is scheduler
    assert isinstance(trainer.coefficient_schedulers["l0"], CoefficientScheduler)

    l0_losses: list[float] = []
    coefficients: list[float] = []
    for _ in range(16):
        step_output = trainer.step(torch.randn(8, 64))
        l0_losses.append(step_output.losses["l0_loss"].item())
        coefficients.append(trainer.get_coefficients()["l0"])

    # zero pressure during formation: the SAE's sparsity loss is exactly 0
    assert l0_losses[0] == pytest.approx(0.0)
    assert all(coefficient == pytest.approx(0.0) for coefficient in coefficients[:15])

    # the first post-warm-up controller tick ramps the pressure above zero
    assert coefficients[15] > 0.0
    assert coefficients[15] == pytest.approx(scheduler.value)

    # the existing loop stepped and fed the installed scheduler throughout
    assert scheduler.n_observations == 16
    assert scheduler.current_step == 16
    assert scheduler.ticks == 3


def test_l0_coefficient_scales_jumprelu_sparsity_loss() -> None:
    sae = JumpReLUTrainingSAE(build_jumprelu_sae_training_cfg())
    batch = torch.randn(16, 64)
    feature_acts, hidden_pre = sae.encode_with_hidden_pre(batch)
    sae_out = sae.decode(feature_acts)

    losses = [
        sae.calculate_aux_loss(
            TrainStepInput(
                sae_in=batch,
                coefficients={"l0": coefficient},
                dead_neuron_mask=None,
                n_training_steps=0,
                is_logging_step=False,
            ),
            feature_acts,
            hidden_pre,
            sae_out,
        )["l0_loss"].item()
        for coefficient in (0.0, 1.0, 2.0)
    ]

    # the scheduled coefficient enters the sparsity loss linearly, so
    # pacing it paces the sparsity pressure exactly
    assert losses[1] > 0.0
    assert losses[0] == pytest.approx(0.0)
    assert losses[2] == pytest.approx(2.0 * losses[1])


def test_trainer_checkpoint_round_trips_paced_scheduler_state(
    tmp_path: Path,
) -> None:
    trainer = _build_jumprelu_trainer()
    scheduler = pace_l0_from_loss_curvature(
        trainer, target_l0=32.0, update_interval=2, warm_up_ticks=1
    )
    for _ in range(8):
        trainer.step(torch.randn(8, 64))

    checkpoint_dir = tmp_path / "checkpoint"
    trainer.save_trainer_state(checkpoint_dir)

    resumed_trainer = _build_jumprelu_trainer()
    resumed_scheduler = pace_l0_from_loss_curvature(
        resumed_trainer, target_l0=32.0, update_interval=2, warm_up_ticks=1
    )
    resumed_trainer.sae.load_state_dict(trainer.sae.state_dict())
    resumed_trainer.load_trainer_state(checkpoint_dir)

    # the existing checkpoint path serialized the paced scheduler verbatim
    assert resumed_scheduler.state_dict() == scheduler.state_dict()

    continuation = torch.randn(8, 64)
    expected = trainer.step(continuation)
    resumed = resumed_trainer.step(continuation)
    assert resumed.losses["mse_loss"].item() == pytest.approx(
        expected.losses["mse_loss"].item()
    )
    assert resumed.losses["l0_loss"].item() == pytest.approx(
        expected.losses["l0_loss"].item()
    )
    assert resumed_scheduler.state_dict() == scheduler.state_dict()
