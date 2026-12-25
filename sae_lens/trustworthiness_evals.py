"""Source-free trustworthiness checks for SAE reason-codes.

Adapted from "A Two-Axis Evaluation Metric for Trustworthiness in Sparse
Autoencoders for Mechanistic Interpretability" (arXiv:2612.18644), which makes
two label-free axes of reason-code trustworthiness operational without needing
a ground-truth feature dictionary:

- Axis 1, scope: is an input the SAE is asked to explain in scope for the SAE,
  read from per-input reconstruction metrics against an in-distribution
  reference batch?
- Axis 2, recovery gap: does the surfaced top-k explanation carry the concept
  that drove the decision, measured as the drop in decodability from the full
  latent code to the surfaced top-k on matched pairs differing only in the
  concept?

Decodability is parameter-free here: the cosine between the decoded latent
difference of a matched pair and the pair's activation difference. The surfaced
set is additionally compared against random feature subsets of the same size
with a one-sided permutation test, which is what makes the paper's blindness
case (a concept whose reconstruction looks healthy while its surfaced top-k
decodes it no better than random latents would) detectable.
"""

from collections.abc import Iterable, Mapping
from typing import Any

import torch
from transformer_lens.HookedTransformer import HookedRootModule

from sae_lens.saes.sae import SAE
from sae_lens.training.activation_scaler import ActivationScaler
from sae_lens.util import (
    extract_stop_at_layer_from_tlens_hook_name,
    get_special_token_ids,
)

_NORM_EPS = 1e-6


def _dense_acts(feature_acts: torch.Tensor) -> torch.Tensor:
    """TopK SAEs may return sparse activations; selection ops need dense ones."""
    return feature_acts.to_dense() if feature_acts.is_sparse else feature_acts


def _topk_mask(values: torch.Tensor, k: int) -> torch.Tensor:
    """Boolean mask over the final dimension selecting the k largest entries."""
    k = min(k, values.shape[-1])
    mask = torch.zeros_like(values, dtype=torch.bool)
    _, indices = torch.topk(values, k=k, dim=-1)
    mask.scatter_(-1, indices, True)
    return mask


def keep_topk_acts(feature_acts: torch.Tensor, k: int) -> torch.Tensor:
    """
    Keep only the k largest feature activations per row, zeroing the rest.

    This is the surfaced reason-code an SAE deployment would attach to an
    input. Rows with fewer than k active features keep their whole support.
    """
    return feature_acts * _topk_mask(feature_acts, k)


def keep_random_k_acts(feature_acts: torch.Tensor, k: int) -> torch.Tensor:
    """
    Keep k randomly chosen active feature activations per row, zeroing the rest.

    Rows with fewer than k active features keep their whole active support,
    matching keep_topk_acts, which also keeps zero-valued entries in that case.
    """
    noise = torch.rand_like(feature_acts).masked_fill(feature_acts <= 0, -1.0)
    return feature_acts * _topk_mask(noise, k)


@torch.no_grad()
def per_input_relative_reconstruction_error(
    sae: SAE[Any], activations: torch.Tensor
) -> torch.Tensor:
    """
    Relative reconstruction error per input row: ||x - x_hat|| / ||x||.
    """
    sae_in = activations.to(sae.device)
    recons = sae.decode(sae.encode(sae_in)).to(sae_in.dtype)
    residual = (sae_in - recons).norm(dim=-1)
    return residual / sae_in.norm(dim=-1).clamp(min=_NORM_EPS)


@torch.no_grad()
def concept_decodability(
    sae: SAE[Any],
    feature_acts_with: torch.Tensor,
    feature_acts_without: torch.Tensor,
    delta_activations: torch.Tensor,
) -> torch.Tensor:
    """
    Per-pair cosine between a decoded latent difference and an activation
    difference.

    A value near 1 means the given latents decode the concept distinguishing
    the matched pair; a value near 0 means they carry nothing about it. The
    decoder bias cancels in the difference, so the measure is unaffected by
    b_dec.
    """
    decoded_delta = sae.decode(feature_acts_with) - sae.decode(feature_acts_without)
    target = delta_activations.to(decoded_delta.device)
    numerator = (decoded_delta * target).sum(dim=-1)
    target_norm = target.norm(dim=-1).clamp(min=_NORM_EPS)
    denominator = (decoded_delta.norm(dim=-1) * target_norm).clamp(min=_NORM_EPS)
    return numerator / denominator


def _percentile_interval(samples: torch.Tensor, ci: float) -> tuple[float, float]:
    return (
        torch.quantile(samples, (1.0 - ci) / 2.0).item(),
        torch.quantile(samples, (1.0 + ci) / 2.0).item(),
    )


def _bootstrap_mean_ci(
    values: torch.Tensor, n_bootstrap: int, ci: float
) -> tuple[float, float]:
    indices = torch.randint(
        0, values.numel(), (n_bootstrap, values.numel()), device=values.device
    )
    return _percentile_interval(values[indices].mean(dim=1), ci)


def _bootstrap_mean_difference_ci(
    values: torch.Tensor,
    reference_values: torch.Tensor,
    n_bootstrap: int,
    ci: float,
) -> tuple[float, float]:
    indices = torch.randint(
        0, values.numel(), (n_bootstrap, values.numel()), device=values.device
    )
    reference_indices = torch.randint(
        0,
        reference_values.numel(),
        (n_bootstrap, reference_values.numel()),
        device=reference_values.device,
    )
    means = values[indices].mean(dim=1)
    reference_means = reference_values[reference_indices].mean(dim=1)
    return _percentile_interval(means - reference_means, ci)


@torch.no_grad()
def get_scope_metrics(
    sae: SAE[Any],
    probe_activations: torch.Tensor,
    reference_activations: torch.Tensor,
    *,
    floor: float = 0.05,
    quantile: float = 0.95,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
) -> dict[str, Any]:
    """
    Axis 1: read whether probe inputs are in scope for the SAE from label-free
    per-input reconstruction metrics.

    The probe batch is compared against an in-distribution reference batch of
    activations. `in_scope_fraction` is the fraction of probe inputs whose
    relative reconstruction error falls below the reference quantile, and
    `in_scope` holds when the upper bound of the bootstrap confidence interval
    on the mean relative-error difference stays below `floor`, a pre-registered
    tolerance in relative-error units.
    """
    probe_err = per_input_relative_reconstruction_error(sae, probe_activations)
    reference_err = per_input_relative_reconstruction_error(sae, reference_activations)
    delta_ci_low, delta_ci_high = _bootstrap_mean_difference_ci(
        probe_err, reference_err, n_bootstrap, ci
    )
    threshold = torch.quantile(reference_err, quantile)
    return {
        "probe_rel_err_mean": probe_err.mean().item(),
        "reference_rel_err_mean": reference_err.mean().item(),
        "delta_rel_err": (probe_err.mean() - reference_err.mean()).item(),
        "delta_rel_err_ci_low": delta_ci_low,
        "delta_rel_err_ci_high": delta_ci_high,
        "in_scope_fraction": (probe_err <= threshold).float().mean().item(),
        "in_scope": delta_ci_high <= floor,
    }


@torch.no_grad()
def get_recovery_gap_metrics(
    sae: SAE[Any],
    activations_with_concept: torch.Tensor,
    activations_without_concept: torch.Tensor,
    k: int,
    *,
    n_random: int = 200,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """
    Axis 2: the recovery gap between the full latent code and the surfaced
    top-k, on matched pairs of activations differing only in the concept.

    `recovery_gap` is how much better the full code decodes the concept than
    the surfaced top-k does. `random_permutation_p_value` comes from a
    one-sided permutation test of the surfaced set against random feature
    subsets of the same size, and `surfaced_set_carries_concept` is False when
    the surfaced set decodes the concept no better than random latents would,
    which is the paper's blindness case. The random control is only
    informative when the full code is denser than k features.
    """
    x_with = activations_with_concept.to(sae.device)
    x_without = activations_without_concept.to(sae.device)
    delta_x = x_with - x_without
    z_with = _dense_acts(sae.encode(x_with))
    z_without = _dense_acts(sae.encode(x_without))

    full_decodability = concept_decodability(sae, z_with, z_without, delta_x)
    surfaced_decodability = concept_decodability(
        sae, keep_topk_acts(z_with, k), keep_topk_acts(z_without, k), delta_x
    )
    gap = full_decodability - surfaced_decodability

    random_decodability = torch.stack([
        concept_decodability(
            sae,
            keep_random_k_acts(z_with, k),
            keep_random_k_acts(z_without, k),
            delta_x,
        ).mean()
        for _ in range(n_random)
    ])
    # one-sided permutation p-value, smoothed by one to keep it finite
    exceedances = (random_decodability >= surfaced_decodability.mean()).sum()
    p_value = (1.0 + exceedances.item()) / (1.0 + n_random)
    gap_ci_low, gap_ci_high = _bootstrap_mean_ci(gap, n_bootstrap, ci)

    return {
        "k": k,
        "full_code_decodability": full_decodability.mean().item(),
        "surfaced_decodability": surfaced_decodability.mean().item(),
        "random_decodability_mean": random_decodability.mean().item(),
        "recovery_gap": gap.mean().item(),
        "recovery_gap_ci_low": gap_ci_low,
        "recovery_gap_ci_high": gap_ci_high,
        "random_permutation_p_value": p_value,
        "surfaced_set_carries_concept": p_value < alpha,
    }


@torch.no_grad()
def get_trustworthiness_metrics(
    sae: SAE[Any],
    activations: torch.Tensor,
    concept_direction: torch.Tensor,
    k: int,
    *,
    concept_scale: float = 1.0,
) -> dict[str, dict[str, Any]]:
    """
    Run both axes on matched pairs built by adding a concept direction to a
    batch of activations.

    `concept_direction` is normalized to unit norm and `concept_scale` sets its
    amplitude, so each pair differs only in the concept. The unmodified batch
    doubles as the in-distribution reference for the scope check. Pick
    `concept_scale` on the scale of the activations themselves, so the concept
    is neither invisible nor off-manifold.
    """
    direction = concept_direction.to(activations.device)
    direction = direction / direction.norm().clamp(min=_NORM_EPS)
    probe = activations + concept_scale * direction
    return {
        "scope": get_scope_metrics(sae, probe, activations),
        "recovery_gap": get_recovery_gap_metrics(sae, probe, activations, k),
    }


@torch.no_grad()
def run_trustworthiness_evals(
    sae: SAE[Any],
    model: HookedRootModule,
    activation_scaler: ActivationScaler,
    batch_tokens: torch.Tensor,
    concept_direction: torch.Tensor,
    k: int,
    concept_scale: float = 1.0,
    exclude_special_tokens: Iterable[int] | bool = True,
    model_kwargs: Mapping[str, Any] = {},
) -> dict[str, dict[str, Any]]:
    """
    Run the two-axis trustworthiness check on one batch of tokens.

    Follows the activation-extraction contract of the rest of sae_lens.evals:
    cache the SAE's hook, scale the activations, and drop special-token
    positions. The cached activations are the in-distribution reference, and
    the matched pairs come from adding `concept_direction` to them.
    """
    hook_name = sae.cfg.metadata.hook_name
    hook_head_index = sae.cfg.metadata.hook_head_index
    if hook_name is None:
        raise ValueError("sae.cfg.metadata.hook_name must be set to run evals.")

    if exclude_special_tokens is True:
        ignore_tokens = list(get_special_token_ids(model.tokenizer))  # type: ignore
    elif exclude_special_tokens:
        ignore_tokens = list(exclude_special_tokens)
    else:
        ignore_tokens = None

    _, cache = model.run_with_cache(
        batch_tokens,
        prepend_bos=False,
        names_filter=[hook_name],
        stop_at_layer=extract_stop_at_layer_from_tlens_hook_name(hook_name),
        **model_kwargs,
    )
    # we would include hook z, except that we now have base SAE's
    # which will do their own reshaping for hook z.
    has_head_dim_key_substrings = ["hook_q", "hook_k", "hook_v", "hook_z"]
    if hook_head_index is not None:
        original_act = cache[hook_name][:, :, hook_head_index]
    elif any(substring in hook_name for substring in has_head_dim_key_substrings):
        original_act = cache[hook_name].flatten(-2, -1)
    else:
        original_act = cache[hook_name]
    del cache

    activations = activation_scaler.scale(original_act).to(sae.device)

    if ignore_tokens:
        mask = torch.logical_not(
            torch.any(
                torch.stack([batch_tokens == token for token in ignore_tokens], dim=0),
                dim=0,
            )
        )
        flattened = activations[mask.to(activations.device)]
    else:
        flattened = activations.reshape(-1, activations.shape[-1])

    return get_trustworthiness_metrics(
        sae, flattened, concept_direction, k, concept_scale=concept_scale
    )
