"""Consistency-oriented auxiliary losses for sparse-coding SAE training.

Adapted from "Beyond SAEs: Consistent Concept Discovery with Sparse Coding"
(ConSDL, arXiv:2610.23801), which trains dictionaries through per-sample sparse
coding and reports large cross-seed dictionary and coefficient consistency
gains over SAE baselines.

This module ports ConSDL's two training-signal components onto the
matching-pursuit sparse-coding encoder that SAELens already ships, as
auxiliary losses returned from the calculate_aux_loss seam:

- A sparse-code refit loss (paper Eq. 2 and Eq. 5): coefficient magnitudes are
  re-solved by projected gradient descent on the reconstruction objective
  restricted to the encoder's support, and the dictionary is additionally
  trained to reconstruct the input from these refitted coefficients, which are
  detached so the dictionary update does not backpropagate through coefficient
  estimation.
- An atom-similarity penalty (paper Eq. 4): co-active decoder atoms whose
  cosine similarity exceeds a margin are pushed apart, discouraging the
  near-duplicate atoms that hurt cross-seed dictionary consistency.

ConSDL's FISTA sparse-coding encoder is substituted with the existing
matching-pursuit encoder (both solve per-sample nonnegative sparse
approximation), and its alternating dictionary-only reconstruction update is
added on top of the standard SAELens MSE path rather than replacing it. The
1/2 factor on the paper's reconstruction objective is absorbed into the loss
coefficients to match SAELens's MSE convention.

To train with the standard SAELens training loop, register the class:

    from sae_lens.registry import register_sae_training_class
    from sae_lens.training.sparse_code_consistency import (
        SparseCodingConsistencyTrainingSAE,
        SparseCodingConsistencyTrainingSAEConfig,
    )

    register_sae_training_class(
        "sparse_coding_consistency",
        SparseCodingConsistencyTrainingSAE,
        SparseCodingConsistencyTrainingSAEConfig,
    )
"""

from dataclasses import dataclass

import torch
from typing_extensions import override

from sae_lens.saes.matching_pursuit_sae import (
    MatchingPursuitSAEConfig,
    MatchingPursuitTrainingSAE,
    MatchingPursuitTrainingSAEConfig,
)
from sae_lens.saes.sae import SAEConfig, TrainStepInput


@dataclass
class SparseCodingConsistencyTrainingSAEConfig(MatchingPursuitTrainingSAEConfig):
    """
    Configuration class for training a SparseCodingConsistencyTrainingSAE.

    Args:

        atom_similarity_margin (float): Cosine similarity margin above which
            co-active decoder atom pairs are penalized (mu in the paper's Eq. 4).
        atom_similarity_coefficient (float): Weight of the atom-similarity penalty
            (gamma_sim in the paper's total loss).
        refit_steps (int): Number of projected-gradient steps used to refit
            coefficient magnitudes on the encoder's support (T_refit in the
            paper's Eq. 2).
        refit_loss_coefficient (float): Weight of the reconstruction loss on the
            refitted sparse codes (the paper's L_rec).
        residual_threshold (float): residual error at which to stop selecting
            latents. Inherited from MatchingPursuitTrainingSAEConfig.
        max_iterations (int | None): Maximum iterations (default: d_in if set to
            None). Inherited from MatchingPursuitTrainingSAEConfig.
        stop_on_duplicate_support (bool): Whether to stop selecting latents if the
            support set has not changed from the previous iteration. Inherited
            from MatchingPursuitTrainingSAEConfig.
        d_in (int): Input dimension (dimensionality of the activations being
            encoded). Inherited from SAEConfig.
        d_sae (int): SAE latent dimension (number of features in the SAE).
            Inherited from SAEConfig.
        dtype (str): Data type for the SAE parameters. Inherited from SAEConfig.
        device (str): Device to place the SAE on. Inherited from SAEConfig.
        apply_b_dec_to_input (bool): Whether to apply decoder bias to the input
            before encoding. Inherited from SAEConfig.
        normalize_activations (Literal["none", "expected_average_only_in", "constant_norm_rescale", "layer_norm"]):
            Normalization strategy for input activations. Inherited from SAEConfig.
        reshape_activations (Literal["none", "hook_z"]): How to reshape activations
            (useful for attention head outputs). Inherited from SAEConfig.
        metadata (SAEMetadata): Metadata about the SAE training (model name, hook
            name, etc.). Inherited from SAEConfig.
    """

    atom_similarity_margin: float = 0.9
    atom_similarity_coefficient: float = 1.0
    refit_steps: int = 5
    refit_loss_coefficient: float = 1.0

    @override
    @classmethod
    def architecture(cls) -> str:
        return "sparse_code_consistency"

    @override
    def get_inference_config_class(self) -> type[SAEConfig]:
        # trained models encode with matching pursuit at inference
        return MatchingPursuitSAEConfig


class SparseCodingConsistencyTrainingSAE(MatchingPursuitTrainingSAE):
    """
    Matching-pursuit training SAE with sparse-coding consistency auxiliary losses.

    Adds two auxiliary losses on top of the standard matching-pursuit training
    objective: a reconstruction loss on refitted sparse codes, which updates the
    dictionary from per-sample-optimized coefficients treated as constants, and
    a margin penalty that pushes apart co-active decoder atoms which are nearly
    duplicates.
    """

    cfg: SparseCodingConsistencyTrainingSAEConfig  # type: ignore[assignment]

    @override
    def calculate_aux_loss(
        self,
        step_input: TrainStepInput,
        feature_acts: torch.Tensor,
        hidden_pre: torch.Tensor,
        sae_out: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        sae_in_centered = self.process_sae_in(step_input.sae_in)
        refit_acts = refit_sparse_codes(
            sae_in_centered, feature_acts, self.W_dec, self.cfg.refit_steps
        )
        refit_sae_out = refit_acts @ self.W_dec
        refit_loss = (
            self.mse_loss_fn(refit_sae_out, sae_in_centered).sum(dim=-1).mean()
        )
        atom_similarity_loss = atom_similarity_penalty(
            feature_acts, self.W_dec, self.cfg.atom_similarity_margin
        )
        return {
            "sparse_code_refit_loss": self.cfg.refit_loss_coefficient * refit_loss,
            "atom_similarity_loss": (
                self.cfg.atom_similarity_coefficient * atom_similarity_loss
            ),
        }


def _spectral_norm_squared(
    W_dec: torch.Tensor, n_power_iterations: int = 32
) -> torch.Tensor:
    """
    Estimate the squared spectral norm of W_dec with power iteration.

    Used to set a stable projected-gradient step size of 1 / sigma_max^2,
    following the step-size rule in ConSDL's Appendix B.

    Args:

        W_dec (torch.Tensor): Decoder weight matrix, shape (d_sae, d_in).
        n_power_iterations (int): Number of power iterations.

    Returns:
        Scalar tensor estimate of sigma_max(W_dec)^2.
    """
    with torch.no_grad():
        v = torch.randn(W_dec.shape[1], device=W_dec.device, dtype=W_dec.dtype)
        v = v / v.norm().clamp_min(1e-12)
        for _ in range(n_power_iterations):
            u = W_dec @ v
            u = u / u.norm().clamp_min(1e-12)
            v = W_dec.T @ u
            v = v / v.norm().clamp_min(1e-12)
        return (W_dec @ v).norm().square().clamp_min(1e-12)


def refit_sparse_codes(
    sae_in_centered: torch.Tensor,
    feature_acts: torch.Tensor,
    W_dec: torch.Tensor,
    n_steps: int = 5,
) -> torch.Tensor:
    """
    Refit sparse-code magnitudes on the existing support via projected gradient descent.

    Solves the nonnegative least-squares reconstruction problem restricted to the
    support of feature_acts (ConSDL Eq. 2), correcting magnitude bias in the
    encoder pass before the dictionary update. Coefficients are computed without
    gradients so the dictionary update does not backpropagate through
    coefficient estimation.

    Args:

        sae_in_centered (torch.Tensor): Input activations after input processing,
            shape (..., d_in).
        feature_acts (torch.Tensor): Encoder feature activations, shape
            (..., d_sae).
        W_dec (torch.Tensor): Decoder weight matrix, shape (d_sae, d_in).
        n_steps (int): Number of projected gradient descent steps.

    Returns:
        torch.Tensor of shape (..., d_sae) with refitted coefficients.
    """
    with torch.no_grad():
        flat_sae_in = sae_in_centered.reshape(-1, sae_in_centered.shape[-1])
        acts = feature_acts.detach().reshape(-1, feature_acts.shape[-1]).clone()
        support = acts > 0
        step_size = 1.0 / _spectral_norm_squared(W_dec)
        for _ in range(n_steps):
            residual = acts @ W_dec - flat_sae_in
            acts = ((acts - step_size * (residual @ W_dec.T)) * support).relu()
        return acts.reshape(feature_acts.shape)


def atom_similarity_penalty(
    feature_acts: torch.Tensor,
    W_dec: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    """
    Squared-margin penalty on co-active decoder atom pairs that are near-duplicates.

    Every pair of atoms that fire together somewhere in the batch and whose
    cosine similarity exceeds margin contributes its squared excess similarity
    (ConSDL Eq. 4). Atoms inactive in the batch are excluded exactly, since they
    cannot form co-active pairs. Gradients flow only through the decoder; pair
    selection is not differentiated through.

    Args:

        feature_acts (torch.Tensor): Feature activations, shape (..., d_sae).
        W_dec (torch.Tensor): Decoder weight matrix, shape (d_sae, d_in).
        margin (float): Cosine similarity margin.

    Returns:
        Scalar tensor penalty (zero if no co-active pair violates the margin).
    """
    flat_acts = feature_acts.detach().reshape(-1, feature_acts.shape[-1])
    support = flat_acts > 0
    active_atoms = support.any(dim=0)
    W_active = W_dec[active_atoms]
    W_active = W_active / W_active.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    similarity = W_active @ W_active.T
    with torch.no_grad():
        active_support = support[:, active_atoms].to(W_dec.dtype)
        coactive_counts = active_support.T @ active_support
        pair_mask = (coactive_counts > 0) & (similarity.detach() > margin)
        pair_mask.fill_diagonal_(False)
    violation = (similarity - margin).square() * pair_mask
    return violation.sum() / pair_mask.sum().clamp_min(1)
