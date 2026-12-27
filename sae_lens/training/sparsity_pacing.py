"""Self-paced sparsity-pressure scheduling for SAE training.

Adapted from S2-JEPA ("Self-Sparsifying Representations in Joint-Embedding
Predictive Architectures", arxiv:2612.29447), which replaces a fixed sparsity
schedule with two feedback controllers that adapt throughout learning without
labels or reference runs:

- Sparsification pacing from loss curvature (their Eq. 6): after a
  zero-pressure warm-up in which features form before any sparsity is
  applied, the sparsity target declines monotonically — held fixed when the
  loss-curvature statistic spikes, stepped faster while curvature is
  falling, and stepped slowly otherwise.
- Optimization-strength correction from code density (their Eq. 7): the
  effective pressure is rescaled by the measured active-feature count
  relative to its target, through the paper's sqrt-damped log-space update.

The mapping onto this repo's training loop:

- The paper's sparsity target and penalty strength are folded into the one
  lever the trainer exposes per step: the l0 coefficient consumed as
  `TrainStepInput.coefficients["l0"]` (e.g. by `JumpReLUTrainingSAE`).
- The paper's per-epoch Hessian power iteration is substituted by a
  parameter-free loss-trajectory statistic (the log relative change of the
  reconstruction-loss EMA), which approximates the same signal — a spike
  flags an unstable squeeze, a falling slope flags convergence.
- The paper's controller corrects the learning rate against the warm-up
  density (`m* = sqrt(f_ref / f_t)`); the l0 coefficient is the strength
  lever available at this seam, so the correction anchors to `target_l0`
  instead: denser than target strengthens the pursuit, sparser relaxes it.
  The paper's sqrt damping, log-space fractional update, and clipping are
  kept verbatim.

`CurvaturePacedL0Scheduler` is a drop-in `CoefficientScheduler`: the existing
training loop steps it and forwards its value through
`TrainStepInput.coefficients["l0"]` unchanged. `pace_l0_from_loss_curvature`
installs it on a `SAETrainer` whose SAE exposes an "l0" coefficient:

    trainer = SAETrainer(cfg=trainer_cfg, sae=sae, data_provider=store)
    pace_l0_from_loss_curvature(trainer, target_l0=32.0)
    trainer.fit()
"""

import math
from collections import deque
from statistics import pstdev
from typing import Any

import torch
from typing_extensions import override

from sae_lens.saes.sae import TrainStepOutput
from sae_lens.training.optim import CoefficientScheduler
from sae_lens.training.sae_trainer import SAETrainer

# S2-JEPA Table A1: one shared set of controller constants across all settings.
# The paper's mu-steps (0.025 / 0.05 over a 2.5-wide target range) normalize
# to these fractions of the ramp per update.
_SLOW_STEP = 0.01
_FAST_STEP = 0.02
_FAST_STEP_THRESHOLD = -0.02
_SLOPE_WINDOW = 5
_NOISE_WINDOW = 10
_DENSITY_BETA = 0.7


class CurvaturePacedL0Scheduler(CoefficientScheduler):
    """L0-coefficient scheduler paced by loss curvature and corrected by density.

    Two controllers compose multiplicatively:

    - `paced_value` ramps from `initial_value` toward `final_value` on an
      `update_interval`-step cadence. The ramp holds at zero pressure for the
      first `warm_up_ticks` ticks (feature formation, matching the paper's
      warm-up), then advances monotonically: a curvature spike holds the ramp,
      a falling curvature slope advances it by `_FAST_STEP`, anything else by
      `_SLOW_STEP`. This replaces the fixed linear warm-up of
      `CoefficientScheduler`, which advances on the clock whether or not the
      current sparsity level is still learning.
    - `density_correction` rescales the paced value by the measured l0
      relative to `target_l0`, updated by the paper's damped log-space law.
      Denser than target strengthens the sparsity pressure; sparser than
      target relaxes it, protecting the gradient-starved regime the paced
      ramp is meant to avoid.

    The effective value is `paced_value * density_correction`; before the
    first pacing tick it is exactly `initial_value`.
    """

    loss_ema: float | None
    density_ema: float | None
    prev_tick_loss: float | None
    last_q: float | None
    q_increments: deque[float]
    paced_value: float
    progress: float
    density_correction: float
    ticks: int
    n_observations: int

    def __init__(
        self,
        final_value: float,
        *,
        target_l0: float,
        initial_value: float | None = None,
        update_interval: int = 100,
        warm_up_ticks: int = 10,
        density_correction_bounds: tuple[float, float] = (0.5, 2.0),
        loss_ema_beta: float = 0.95,
        density_ema_beta: float = 0.9,
    ):
        """
        Configure the scheduler.

        Args:
            final_value: l0 coefficient the ramp converges to (the value the trainer would otherwise use for the whole run).
            target_l0: active-feature count per item the density controller steers toward.
            initial_value: l0 coefficient held during the warm-up (defaults to 0.0, the paper's zero-pressure warm-up).
            update_interval: training steps between controller updates (the paper updates per epoch).
            warm_up_ticks: controller updates to hold at `initial_value` before the ramp starts (the paper uses 10 epochs).
            density_correction_bounds: (lower, upper) clip on the density correction factor.
            loss_ema_beta: EMA decay for the reconstruction loss.
            density_ema_beta: EMA decay for the measured l0.
        """
        if final_value <= 0:
            raise ValueError(f"final_value must be positive, got {final_value}.")
        if target_l0 <= 0:
            raise ValueError(f"target_l0 must be positive, got {target_l0}.")
        if initial_value is None:
            initial_value = 0.0
        if not 0 <= initial_value <= final_value:
            raise ValueError(f"initial_value must be in [0, final_value].")
        if update_interval < 1:
            raise ValueError(f"update_interval must be >= 1, got {update_interval}.")
        if warm_up_ticks < 1:
            raise ValueError(f"warm_up_ticks must be >= 1, got {warm_up_ticks}.")
        lower, upper = density_correction_bounds
        if not 0 < lower <= 1.0 <= upper:
            raise ValueError(f"invalid density bounds {density_correction_bounds}.")
        if not 0 <= loss_ema_beta < 1:
            raise ValueError(f"loss_ema_beta must be in [0, 1), got {loss_ema_beta}.")
        if not 0 <= density_ema_beta < 1:
            raise ValueError(f"density_ema_beta must be in [0, 1).")

        # warm_up_steps=0 so the base class never reports the final value
        # before the first step; the paced ramp owns all warm-up behavior.
        super().__init__(warm_up_steps=0, final_value=final_value)

        self.target_l0 = target_l0
        self.initial_value = initial_value
        self.update_interval = update_interval
        self.warm_up_ticks = warm_up_ticks
        self.density_correction_bounds = density_correction_bounds
        self.loss_ema_beta = loss_ema_beta
        self.density_ema_beta = density_ema_beta

        self.paced_value = initial_value
        self.current_value = initial_value
        self.progress = 0.0
        self.density_correction = 1.0
        self.ticks = 0
        self.n_observations = 0
        self.loss_ema = None
        self.density_ema = None
        self.prev_tick_loss = None
        self.last_q = None
        self.q_increments = deque(maxlen=_NOISE_WINDOW)

    def observe(self, mse_loss: float, batch_l0: float) -> None:
        """Record one training step's reconstruction loss and mean active-feature count.

        Called after each training step (the install helper wires this up);
        the controllers read these observations on each update tick.
        """
        self.n_observations += 1
        if self.loss_ema is None or self.density_ema is None:
            self.loss_ema = mse_loss
            self.density_ema = batch_l0
            return
        self.loss_ema = _ema(self.loss_ema, mse_loss, self.loss_ema_beta)
        self.density_ema = _ema(self.density_ema, batch_l0, self.density_ema_beta)

    @override
    def step(self) -> float:
        """Advance the controllers and return the effective l0 coefficient.

        Stepped by the training loop after each optimization step, exactly as
        for the base `CoefficientScheduler`.
        """
        if self.n_observations >= (self.ticks + 1) * self.update_interval:
            self._update_controllers()
        self.current_value = self.paced_value * self.density_correction
        self.current_step += 1
        return self.current_value

    def _update_controllers(self) -> None:
        """Run one S2-JEPA controller update (the paper's per-epoch update)."""
        self.ticks += 1
        assert self.loss_ema is not None and self.density_ema is not None
        if self.prev_tick_loss is None or self.prev_tick_loss <= 0.0:
            # baseline tick: nothing to compare against yet, and the warm-up
            # keeps the ramp at zero pressure, so only record the reference
            self.prev_tick_loss = self.loss_ema
            return

        # log relative change of the smoothed loss: the paper's log top
        # Hessian eigenvalue, proxied by the loss trajectory itself
        relative_change = (self.loss_ema - self.prev_tick_loss) / self.prev_tick_loss
        self.prev_tick_loss = self.loss_ema
        q = _log_magnitude(relative_change)
        increment = 0.0 if self.last_q is None else q - self.last_q
        self.last_q = q
        self.q_increments.append(increment)

        if self.ticks <= self.warm_up_ticks:
            # paper's warm-up: hold the sparsity target at zero pressure
            return

        # Eq. 6: hold on a curvature spike, faster while curvature falls
        noise = pstdev(self.q_increments) if len(self.q_increments) > 1 else 0.0
        slope = _mean(self.q_increments, _SLOPE_WINDOW)
        if noise > 0.0 and abs(increment) > 2 * noise:
            delta = 0.0
        elif slope < _FAST_STEP_THRESHOLD:
            delta = _FAST_STEP
        else:
            delta = _SLOW_STEP
        self.progress = min(self.progress + delta, 1.0)
        ramp = self.final_value - self.initial_value
        self.paced_value = self.initial_value + ramp * self.progress

        # Eq. 7: damped log-space correction of the pursuit strength
        raw_correction = (self.density_ema / self.target_l0) ** 0.5
        current = self.density_correction ** (1 - _DENSITY_BETA)
        damped = current * raw_correction**_DENSITY_BETA
        lower, upper = self.density_correction_bounds
        self.density_correction = min(max(damped, lower), upper)

    @override
    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(final_value={self.final_value}, "
            f"paced_value={self.paced_value}, "
            f"density_correction={self.density_correction})"
        )

    @override
    def state_dict(self) -> dict[str, Any]:
        return {
            "current_step": self.current_step,
            "paced_value": self.paced_value,
            "progress": self.progress,
            "density_correction": self.density_correction,
            "ticks": self.ticks,
            "n_observations": self.n_observations,
            "loss_ema": self.loss_ema,
            "density_ema": self.density_ema,
            "prev_tick_loss": self.prev_tick_loss,
            "last_q": self.last_q,
            "q_increments": list(self.q_increments),
        }

    @override
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        for key, value in state_dict.items():
            if key == "q_increments":
                self.q_increments = deque(value, maxlen=_NOISE_WINDOW)
            else:
                setattr(self, key, value)
        # current_value is derived state: restore it immediately so a
        # resumed trainer's next forward reads the loaded coefficient
        # rather than the stale pre-load one
        self.current_value = self.paced_value * self.density_correction


def pace_l0_from_loss_curvature(
    trainer: SAETrainer[Any, Any],
    *,
    target_l0: float,
    initial_value: float | None = None,
    update_interval: int = 100,
    warm_up_ticks: int = 10,
    density_correction_bounds: tuple[float, float] = (0.5, 2.0),
    loss_ema_beta: float = 0.95,
    density_ema_beta: float = 0.9,
) -> CurvaturePacedL0Scheduler:
    """Install curvature-paced l0 scheduling on a built trainer.

    Replaces the trainer's fixed "l0" coefficient scheduler (driven by the
    SAE's `l0_coefficient` / `l0_warm_up_steps` config) with a
    `CurvaturePacedL0Scheduler` that converges to the same final value but
    paces the ramp by loss curvature and corrects the pursuit strength by the
    measured l0 relative to `target_l0`. The trainer's public `step` seam is
    wrapped so every step feeds the scheduler its observations; the rest of
    the training loop (including checkpointing, which serializes the
    scheduler state dict) is untouched.

    Args:
        trainer: trainer whose SAE exposes an "l0" coefficient (e.g. a `JumpReLUTrainingSAE`).
        target_l0: active-feature count per item the density controller steers toward.

        All other keyword arguments are forwarded to
        `CurvaturePacedL0Scheduler`.

    Returns:
        The installed scheduler, for logging or inspection.
    """
    if "l0" not in trainer.coefficient_schedulers:
        raise ValueError(
            "pace_l0_from_loss_curvature requires a trainer with an 'l0' "
            "coefficient (e.g. a JumpReLUTrainingSAE), got coefficient "
            f"schedulers {sorted(trainer.coefficient_schedulers)}."
        )
    existing = trainer.coefficient_schedulers["l0"]
    if isinstance(existing, CurvaturePacedL0Scheduler):
        raise ValueError("The trainer's l0 coefficient is already curvature-paced.")

    scheduler = CurvaturePacedL0Scheduler(
        final_value=float(existing.final_value),
        target_l0=target_l0,
        initial_value=initial_value,
        update_interval=update_interval,
        warm_up_ticks=warm_up_ticks,
        density_correction_bounds=density_correction_bounds,
        loss_ema_beta=loss_ema_beta,
        density_ema_beta=density_ema_beta,
    )
    trainer.coefficient_schedulers["l0"] = scheduler

    original_step = trainer.step

    def observing_step(batch: torch.Tensor) -> TrainStepOutput:
        step_output = original_step(batch)
        scheduler.observe(
            mse_loss=step_output.losses["mse_loss"].item(),
            batch_l0=_batch_l0(step_output.feature_acts),
        )
        return step_output

    trainer.step = observing_step
    return scheduler


def _batch_l0(feature_acts: torch.Tensor) -> float:
    """Mean active-feature count per item in a (batch_size, num_features) tensor."""
    return feature_acts.bool().float().sum(-1).to_dense().mean().item()


def _ema(current: float, value: float, beta: float) -> float:
    return beta * current + (1 - beta) * value


def _log_magnitude(relative_change: float) -> float:
    return math.log(max(abs(relative_change), 1e-12))


def _mean(values: deque[float], window: int) -> float:
    recent = list(values)[-window:]
    return sum(recent) / len(recent) if recent else 0.0
