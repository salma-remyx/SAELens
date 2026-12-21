"""Source-free trustworthiness checks for sparse autoencoders.

Two label-free checks operating on the same (SAE, activation batch)
contract as the ``sae_lens.evals`` metric families, requiring no
ground-truth feature dictionary:

- Axis 1, input scoping: per-input relative reconstruction error, gated
  against an in-distribution reference batch with a robust floor
  criterion (reference median plus n robust standard deviations). Inputs
  above the floor are out of scope for the SAE, so explanations surfaced
  for them should not be trusted regardless of selection quality.
- Axis 2, recovery gap: the drop in concept decodability between the
  full latent code and the top-k subset the SAE actually surfaces,
  measured on matched pairs differing only in the concept
  (``x_plus = x + amplitude * concept_direction`` vs ``x``). A
  random-latent permutation control reports whether the surfaced set
  carries the concept any better than same-size random latent sets.

Adapted from "A Two-Axis Evaluation Metric for Trustworthiness in Sparse
Autoencoders for Mechanistic Interpretability"
(https://arxiv.org/abs/2612.18644), which shows these two checks are
non-redundant: full-code reconstruction never inspects the surfaced
subset, so encoding fidelity does not constrain selection fidelity.

Axis 2 assumes a ReLU-family encoder (TopK / Standard SAEs), for which
the full latent code is ``relu(hidden_pre)`` — exactly the code the
top-k selection selects from, so the surfaced code is the full code
restricted to its top-k support.
"""

import math
from typing import Any

import torch

from sae_lens.saes.sae import SAE

# Consistent standard-deviation estimate from the median absolute
# deviation of gaussian data.
_MAD_TO_SIGMA = 1.4826
_Z_95 = 1.959963984540054


def _relative_error(x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
    denominator = x.norm(dim=-1)
    denominator = torch.where(
        denominator > 0, denominator, torch.ones_like(denominator)
    )
    return (x - x_hat).norm(dim=-1) / denominator


def _normalize_concept_direction(
    concept_direction: torch.Tensor, d_in: int
) -> torch.Tensor:
    if concept_direction.dim() != 1 or concept_direction.numel() != d_in:
        raise ValueError(
            f"concept_direction must be a 1-D tensor of shape ({d_in},), got shape "
            f"{tuple(concept_direction.shape)}"
        )
    if not torch.isfinite(concept_direction).all().item():
        raise ValueError("concept_direction must be finite")
    norm = concept_direction.norm().item()
    if norm == 0.0:
        raise ValueError("concept_direction must be non-zero")
    return concept_direction / norm


def _full_latent_code(sae: SAE[Any], x: torch.Tensor) -> torch.Tensor:
    """Dense ReLU latent code ``relu(hidden_pre)`` of shape (..., d_sae).

    Mirrors the ReLU-family encode path (TopK / Standard SAEs) up to the
    activation function.
    """
    hidden_pre = sae.process_sae_in(x) @ sae.W_enc
    b_enc = getattr(sae, "b_enc", None)
    if b_enc is not None:
        hidden_pre = hidden_pre + b_enc
    if getattr(sae.cfg, "rescale_acts_by_decoder_norm", False):
        hidden_pre = hidden_pre * sae.W_dec.norm(dim=-1)
    return hidden_pre.relu()


def _decodability_from_codes(
    sae: SAE[Any],
    z_plus: torch.Tensor,
    z_minus: torch.Tensor,
    concept_direction: torch.Tensor,
    amplitude: float,
    latent_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Decodability of the concept when reading out a chosen latent set.

    ``latent_mask`` is a boolean tensor of shape (..., d_sae) applied to
    both pair members; ``None`` reads out the full latent code.
    """
    if latent_mask is None:
        z_plus_read = z_plus
        z_minus_read = z_minus
    else:
        z_plus_read = z_plus * latent_mask.to(device=z_plus.device, dtype=z_plus.dtype)
        z_minus_read = z_minus * latent_mask.to(
            device=z_minus.device, dtype=z_minus.dtype
        )
    delta = sae.decode(z_plus_read) - sae.decode(z_minus_read)
    return (delta @ concept_direction.to(delta.dtype)) / amplitude


def _random_mask_like(
    surfaced_mask: torch.Tensor, set_sizes: torch.Tensor
) -> torch.Tensor:
    """Random latent-set mask, one per input, each of that input's surfaced-set size."""
    random_ranks = (
        torch.rand(surfaced_mask.shape, device=surfaced_mask.device)
        .argsort(dim=-1)
        .argsort(dim=-1)
    )
    return random_ranks < set_sizes.unsqueeze(-1)


@torch.no_grad()
def per_input_relative_reconstruction_error(
    sae: SAE[Any], activations: torch.Tensor
) -> torch.Tensor:
    """Label-free per-input relative reconstruction error (Axis 1 signal).

    Args:
        sae: SAE to evaluate.
        activations: activations of shape (..., d_in).

    Returns:
        Per-input relative error ``||x - decode(encode(x))|| / ||x||`` of
        shape (...,).
    """
    activations = activations.to(sae.device)
    recons = sae.decode(sae.encode(activations)).to(activations.dtype)
    return _relative_error(activations, recons)


@torch.no_grad()
def get_input_scope_metrics(
    sae: SAE[Any],
    activations: torch.Tensor,
    reference_activations: torch.Tensor,
    n_sigmas: float = 3.0,
) -> dict[str, float]:
    """Axis 1: flag inputs that are out of scope for the SAE.

    The reference batch defines the in-distribution per-input relative
    reconstruction error; the floor is the reference median plus
    ``n_sigmas`` robust standard deviations (gaussian-consistent MAD
    estimate). Inputs above the floor are out of scope. If the reference
    batch is reconstructed exactly (zero scale), the floor degenerates to
    the reference median and only equally-well-reconstructed inputs pass.

    Args:
        sae: SAE to evaluate.
        activations: probe activations of shape (..., d_in).
        reference_activations: in-distribution activations of shape
            (..., d_in), usually a batch drawn from the training
            distribution.
        n_sigmas: number of robust standard deviations above the
            reference median that still counts as in scope.

    Returns:
        Flat metric dict in the ``sae_lens.evals`` style.
    """
    reference_error = per_input_relative_reconstruction_error(
        sae, reference_activations
    )
    center = reference_error.median()
    scale = _MAD_TO_SIGMA * (reference_error - center).abs().median()
    floor = center + n_sigmas * scale
    rel_error = per_input_relative_reconstruction_error(sae, activations)
    in_scope = rel_error <= floor
    return {
        "input_scope_rel_err_mean": rel_error.mean().item(),
        "input_scope_rel_err_median": rel_error.median().item(),
        "input_scope_reference_mean": reference_error.mean().item(),
        "input_scope_reference_median": center.item(),
        "input_scope_reference_scale": scale.item(),
        "input_scope_floor": floor.item(),
        "input_scope_fraction_in_scope": in_scope.to(torch.float32).mean().item(),
    }


@torch.no_grad()
def concept_decodability(
    sae: SAE[Any],
    base_activations: torch.Tensor,
    concept_direction: torch.Tensor,
    amplitude: float,
    latent_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Concept decodability through a chosen latent set (Axis 2 signal).

    Builds the matched pair ``x_plus = x + amplitude * c`` and
    ``x_minus = x`` (differing only in the concept, with ``c`` the
    unit-normalized concept direction — e.g. a decoder column of
    interest), encodes both with the full latent code, and returns how
    much of the added concept component is recovered when decoding
    through ``latent_mask``:

    ``D = <decode(z_plus * m) - decode(z_minus * m), c> / amplitude``

    ``D == 1`` is perfect linear recovery of the concept through the
    readout set; ``D == 0`` means the readout set carries none of it.

    Args:
        sae: SAE to evaluate.
        base_activations: activations of shape (..., d_in).
        concept_direction: concept direction of shape (d_in,).
        amplitude: positive strength of the added concept component.
        latent_mask: boolean readout mask of shape (..., d_sae), or
            ``None`` for the full latent code.

    Returns:
        Per-input decodability of shape (...,).
    """
    if amplitude <= 0:
        raise ValueError("amplitude must be positive")
    concept = _normalize_concept_direction(
        concept_direction, base_activations.shape[-1]
    ).to(sae.device)
    base = base_activations.to(sae.device)
    z_plus = _full_latent_code(sae, base + amplitude * concept)
    z_minus = _full_latent_code(sae, base)
    return _decodability_from_codes(
        sae, z_plus, z_minus, concept, amplitude, latent_mask
    )


@torch.no_grad()
def get_recovery_gap_metrics(
    sae: SAE[Any],
    base_activations: torch.Tensor,
    concept_direction: torch.Tensor,
    amplitude: float,
    n_random_sets: int = 100,
) -> dict[str, float]:
    """Axis 2: recovery gap between the full latent code and the surfaced top-k.

    The surfaced set is the support of ``sae.encode`` on the
    concept-bearing pair member. Reports decodability through the full
    code and through the surfaced set, their difference (the recovery
    gap, with a 95% normal confidence interval over the batch), and a
    random-latent permutation control: same-size random latent sets form
    the null distribution for "how well any k latents could carry the
    concept". ``concept_decodability_random_p_value`` is the fraction of
    random sets at least as good as the surfaced set: small values mean
    the surfaced set is genuinely informative, while a large value
    combined with a positive gap is the paper's failing mode — the
    surfaced explanation carries no more of the concept than k random
    latents would, even though full-code reconstruction is fine.

    Args:
        sae: SAE to evaluate.
        base_activations: activations of shape (..., d_in).
        concept_direction: concept direction of shape (d_in,).
        amplitude: positive strength of the added concept component.
        n_random_sets: number of random latent sets in the permutation
            control.

    Returns:
        Flat metric dict in the ``sae_lens.evals`` style.
    """
    if n_random_sets <= 0:
        raise ValueError("n_random_sets must be positive")
    if amplitude <= 0:
        raise ValueError("amplitude must be positive")
    concept = _normalize_concept_direction(
        concept_direction, base_activations.shape[-1]
    ).to(sae.device)
    base = base_activations.to(sae.device)
    x_plus = base + amplitude * concept
    z_plus = _full_latent_code(sae, x_plus)
    z_minus = _full_latent_code(sae, base)

    surfaced = sae.encode(x_plus)
    if surfaced.is_sparse:
        surfaced = surfaced.to_dense()
    surfaced_mask = surfaced > 0
    set_sizes = surfaced_mask.sum(dim=-1)

    decodability_full = _decodability_from_codes(
        sae, z_plus, z_minus, concept, amplitude, None
    )
    decodability_surfaced = _decodability_from_codes(
        sae, z_plus, z_minus, concept, amplitude, surfaced_mask
    )
    gap = decodability_full - decodability_surfaced

    random_means = torch.empty(n_random_sets)
    for draw in range(n_random_sets):
        random_mask = _random_mask_like(surfaced_mask, set_sizes)
        random_decodability = _decodability_from_codes(
            sae, z_plus, z_minus, concept, amplitude, random_mask
        )
        random_means[draw] = random_decodability.mean().item()

    surfaced_mean = decodability_surfaced.mean().item()
    n_better = (random_means >= surfaced_mean).sum().item()

    if gap.numel() > 1:
        ci95 = _Z_95 * gap.std() / math.sqrt(gap.numel())
    else:
        ci95 = torch.zeros((), device=gap.device)
    gap_mean = gap.mean()

    return {
        "recovery_gap": gap_mean.item(),
        "recovery_gap_ci95_lower": (gap_mean - ci95).item(),
        "recovery_gap_ci95_upper": (gap_mean + ci95).item(),
        "concept_decodability_full": decodability_full.mean().item(),
        "concept_decodability_surfaced": surfaced_mean,
        "concept_decodability_random_mean": random_means.mean().item(),
        "concept_decodability_random_p_value": (1 + n_better) / (1 + n_random_sets),
        "surfaced_set_size": set_sizes.to(torch.float32).mean().item(),
    }
