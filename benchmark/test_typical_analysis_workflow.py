"""Typical workflow: curvature-paced vs fixed l0 pressure on a sparse task.

Trains two JumpReLU SAEs end-to-end through the real SAETrainer loop on a
synthetic dictionary-learning task whose true codes are 4-sparse: a baseline
with the repo's fixed l0 coefficient (the standard quadratic sparsity loss)
and the same setup with `pace_l0_from_loss_curvature` pacing that coefficient
by loss curvature and correcting it by the measured code density. Reports
reconstruction loss and active feature density for both, and checks that the
pacing mechanism did what it claims inside the live training loop.
"""

import pytest
import torch

from sae_lens.config import SAETrainerConfig
from sae_lens.saes.jumprelu_sae import JumpReLUTrainingSAE, JumpReLUTrainingSAEConfig
from sae_lens.training.sae_trainer import SAETrainer
from sae_lens.training.sparsity_pacing import pace_l0_from_loss_curvature

D_IN = 32
N_ATOMS = 64
N_ACTIVE = 4
BATCH_SIZE = 64
N_STEPS = 1600
L0_COEFFICIENT = 0.01
UPDATE_INTERVAL = 20
WARM_UP_TICKS = 5


def _sparse_code_atoms() -> torch.Tensor:
    """Ground-truth dictionary; true codes are N_ACTIVE-sparse atom sums."""
    atoms = torch.randn(N_ATOMS, D_IN)
    return atoms / atoms.norm(dim=-1, keepdim=True)


def _sparse_code_batch(atoms: torch.Tensor) -> torch.Tensor:
    """One batch of N_ACTIVE-atom superpositions plus small noise."""
    idx = torch.randint(0, N_ATOMS, (BATCH_SIZE, N_ACTIVE))
    amplitudes = torch.rand(BATCH_SIZE, N_ACTIVE) + 0.5
    batch = (amplitudes.unsqueeze(-1) * atoms[idx]).sum(dim=1)
    return batch + 0.05 * torch.randn_like(batch)


def _build_trainer() -> SAETrainer:
    sae = JumpReLUTrainingSAE(
        JumpReLUTrainingSAEConfig(
            d_in=D_IN,
            d_sae=N_ATOMS,
            dtype="float32",
            device="cpu",
            apply_b_dec_to_input=False,
            normalize_activations="none",
            decoder_init_norm=0.1,
            l0_coefficient=L0_COEFFICIENT,
            l0_warm_up_steps=0,
            jumprelu_sparsity_loss_mode="quadratic",
            target_l0=float(N_ACTIVE),
            jumprelu_bandwidth=0.05,
        )
    )
    return SAETrainer(
        cfg=SAETrainerConfig(
            total_training_samples=N_STEPS * BATCH_SIZE,
            train_batch_size_samples=BATCH_SIZE,
            lr=1e-3,
            lr_end=1e-4,
            device="cpu",
        ),
        sae=sae,
        data_provider=iter(()),
    )


def _train(
    trainer: SAETrainer, atoms: torch.Tensor
) -> tuple[list[float], list[float], list[float]]:
    mse_trace: list[float] = []
    l0_trace: list[float] = []
    coefficient_trace: list[float] = []
    for _ in range(N_STEPS):
        step_output = trainer.step(_sparse_code_batch(atoms))
        mse_trace.append(step_output.losses["mse_loss"].item())
        l0_trace.append(
            step_output.feature_acts.bool().float().sum(-1).mean().item()
        )
        coefficient_trace.append(trainer.get_coefficients()["l0"])
    return mse_trace, l0_trace, coefficient_trace


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def test_typical_analysis_workflow() -> None:
    atoms = _sparse_code_atoms()

    fixed_mse, fixed_l0, fixed_coefficients = _train(_build_trainer(), atoms)

    paced_trainer = _build_trainer()
    scheduler = pace_l0_from_loss_curvature(
        paced_trainer,
        target_l0=N_ACTIVE,
        update_interval=UPDATE_INTERVAL,
        warm_up_ticks=WARM_UP_TICKS,
    )
    paced_mse, paced_l0, paced_coefficients = _train(paced_trainer, atoms)

    # the existing loop stepped and fed the installed scheduler throughout
    assert paced_trainer.coefficient_schedulers["l0"] is scheduler
    assert scheduler.n_observations == N_STEPS
    assert scheduler.current_step == N_STEPS
    assert paced_trainer.get_coefficients()["l0"] == pytest.approx(scheduler.value)

    # formation phase: the paced run holds zero sparsity pressure while
    # features form, while the fixed baseline squeezes from the first step
    formation = slice(0, UPDATE_INTERVAL * WARM_UP_TICKS)
    assert max(paced_coefficients[formation]) == pytest.approx(0.0)
    assert min(fixed_coefficients[formation]) == pytest.approx(L0_COEFFICIENT)

    # the paced ramp advanced to (nearly) the same final pressure
    assert 0.9 * L0_COEFFICIENT <= scheduler.paced_value <= L0_COEFFICIENT

    # the run ended denser than target, so the density controller
    # strengthened the pursuit, inside the paper's clip
    assert 1.0 < scheduler.density_correction <= 2.0

    # report the comparison this workflow exists to produce
    tail = slice(N_STEPS - 50, N_STEPS)
    print(f"fixed: mse={_mean(fixed_mse[tail]):.4f} l0={_mean(fixed_l0[tail]):.2f}")
    print(
        f"paced: mse={_mean(paced_mse[tail]):.4f} l0={_mean(paced_l0[tail]):.2f} "
        f"coefficient={scheduler.value:.4f} "
        f"(ramp={scheduler.paced_value:.4f} x corr={scheduler.density_correction:.3f})"
    )
    print(
        f"formation-window mean l0: paced={_mean(paced_l0[formation]):.2f} "
        f"fixed={_mean(fixed_l0[formation]):.2f}"
    )
