"""Typical analysis workflow for the dual-contrastive SAE.

Adapted from "Dual-Contrastive Sparse Autoencoders Reveal Features of Musical
Interpretation" (arXiv:2612.41246). Activations are generated with a
ground-truth work/performance split: each "work" contributes one shared
direction to every performance in its group, and each "performance" adds its
own sparse variation code over disjoint directions. A
DualContrastiveTrainingSAE is dispatched through the architecture registry,
trained on grouped batches by the standard SAETrainer loop, exported as an
inference SAE, and then checked for branch specialization: the control branch
should recover the work identity while the variation branch carries the
performance-specific content.
"""

from collections.abc import Iterator
from pathlib import Path

import torch

from sae_lens.config import SAETrainerConfig
from sae_lens.saes.dual_contrastive_sae import (
    DualContrastiveSAE,
    DualContrastiveTrainingSAE,
    DualContrastiveTrainingSAEConfig,
)
from sae_lens.saes.sae import SAE, TrainingSAE
from sae_lens.training.sae_trainer import SAETrainer


def make_work_performance_dirs(
    d_in: int, n_works: int, n_var_features: int
) -> tuple[torch.Tensor, torch.Tensor]:
    basis, _ = torch.linalg.qr(torch.randn(d_in, d_in))
    return basis[:, :n_works], basis[:, n_works : n_works + n_var_features]


def sample_work_performance_batch(
    work_dirs: torch.Tensor,
    var_dirs: torch.Tensor,
    group_size: int,
    work_magnitude: float = 3.0,
    n_var_active: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    # each group is one "work": a fixed shared direction plus per-sample
    # "performance" variation codes over disjoint directions
    d_in, n_works = work_dirs.shape
    n_var = var_dirs.shape[1]
    works = torch.randperm(n_works)
    xs, work_ids = [], []
    for work in works:
        base = work_magnitude * work_dirs[:, work]
        for _ in range(group_size):
            active = torch.randperm(n_var)[:n_var_active]
            var_code = torch.zeros(n_var)
            var_code[active] = 0.5 + 1.5 * torch.rand(n_var_active)
            xs.append(base + var_dirs @ var_code)
            work_ids.append(work)
    return torch.stack(xs), torch.tensor(work_ids)


class GroupedActivationsProvider(Iterator[torch.Tensor]):
    """
    Data provider matching the repo's plain-tensor contract, where each batch
    lays out consecutive group_size rows per group.
    """

    def __init__(
        self,
        work_dirs: torch.Tensor,
        var_dirs: torch.Tensor,
        group_size: int,
    ) -> None:
        self.work_dirs = work_dirs
        self.var_dirs = var_dirs
        self.group_size = group_size

    def __iter__(self) -> "GroupedActivationsProvider":
        return self

    def __next__(self) -> torch.Tensor:
        batch, _ = sample_work_performance_batch(
            self.work_dirs, self.var_dirs, self.group_size
        )
        return batch


def test_typical_dual_contrastive_workflow(tmp_path: Path) -> None:
    d_in, n_works, group_size, n_steps = 16, 6, 4, 400
    batch_size = n_works * group_size
    work_dirs, var_dirs = make_work_performance_dirs(d_in, n_works, 8)

    train_cfg = DualContrastiveTrainingSAEConfig(
        d_in=d_in,
        d_sae=48,
        k=2,
        group_size=group_size,
        device="cpu",
        dtype="float32",
    )
    # dispatch through the pre-existing architecture registry
    sae = TrainingSAE.from_dict(train_cfg.to_dict())
    assert isinstance(sae, DualContrastiveTrainingSAE)

    trainer = SAETrainer(
        cfg=SAETrainerConfig(
            total_training_samples=n_steps * batch_size,
            train_batch_size_samples=batch_size,
            lr=1e-2,
            lr_end=1e-2,
            device="cpu",
            dead_feature_window=1_000_000,
        ),
        sae=sae,
        data_provider=GroupedActivationsProvider(work_dirs, var_dirs, group_size),
    )
    trainer.fit()

    # the typical export path: save the trained SAE and reload it as an
    # inference SAE for analysis
    sae.save_inference_model(tmp_path)
    inference_sae = SAE.load_from_disk(str(tmp_path), device="cpu")
    assert isinstance(inference_sae, DualContrastiveSAE)

    x_eval, work_ids = sample_work_performance_batch(work_dirs, var_dirs, group_size)
    with torch.no_grad():
        acts = inference_sae.encode(x_eval)
        n_control = inference_sae.n_control_features
        control = torch.nn.functional.normalize(acts[:, :n_control], dim=-1)
        variation = torch.nn.functional.normalize(acts[:, n_control:], dim=-1)
        same_work = work_ids[:, None] == work_ids[None, :]
        off_diag = ~torch.eye(len(x_eval), dtype=torch.bool)
        control_cos = control @ control.T
        same_cos_control = control_cos[same_work & off_diag].mean().item()
        diff_cos_control = control_cos[~same_work & off_diag].mean().item()
        variation_cos = variation @ variation.T
        same_cos_variation = variation_cos[same_work & off_diag].mean().item()
        recon = inference_sae.decode(acts)
        rel_recon_err = (
            (recon - x_eval).pow(2).sum(-1).mean() / x_eval.pow(2).sum(-1).mean()
        ).item()

        # swapping in a same-work partner's control code should barely hurt
        # reconstruction, while a different-work control code breaks it
        n_groups = len(x_eval) // group_size
        grouped_control = acts[:, :n_control].reshape(n_groups, group_size, n_control)
        same_partner = grouped_control.roll(1, dims=1).reshape(-1, n_control)
        cross_partner = acts[:, :n_control].roll(group_size, dims=0)
        variation_acts = acts[:, n_control:]

        def swap_error(partner: torch.Tensor) -> float:
            swapped = inference_sae.decode(torch.cat([partner, variation_acts], dim=-1))
            return (swapped - x_eval).pow(2).sum(-1).mean().item()

        swap_same_err = swap_error(same_partner)
        swap_cross_err = swap_error(cross_partner)

    # the control branch is a work signature: aligned within a work and
    # separated across works
    assert same_cos_control > 0.9
    assert same_cos_control - diff_cos_control > 0.8
    # the variation branch carries performance-specific content instead of
    # collapsing onto the work identity
    assert same_cos_variation < same_cos_control - 0.4
    # the factorization does not throw away the input stream
    assert rel_recon_err < 0.15
    # control codes are interchangeable within a work only
    assert swap_cross_err > 10 * swap_same_err
