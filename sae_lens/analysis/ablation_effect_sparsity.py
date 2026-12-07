"""Metrics for the sparsity of downstream effects of ablating single SAE latents.

Each ablation site (a latent active at a token position) is zeroed within the
SAE reconstruction during a forward pass of the subject model, and the
resulting logits are compared against the logits of the unmodified SAE
reconstruction. The logit differences at the ablated position and the
following positions are median-centered per token (a constant shift at every
logit leaves post-softmax probabilities unchanged), and the resulting
(n_tokens, vocab_size) block of differences is summarized by (L1 / L2)^2
normalized by its size: the effective fraction of vocabulary entries affected.
Smaller values mean sparser downstream effects; a random perturbation of
every logit scores about 2/pi.

This is the ablation sparsity evaluation of Section 4.5 in "Scaling and
evaluating sparse autoencoders" (Gao et al., 2024,
https://arxiv.org/abs/2406.04093).
"""

from collections.abc import Mapping
from functools import partial
from typing import Any

import torch
from transformer_lens.HookedTransformer import HookedRootModule

from sae_lens.saes.sae import SAE, SAEConfig
from sae_lens.training.activation_scaler import ActivationScaler
from sae_lens.training.activations_store import ActivationsStore

# SAEs on attention head inputs need flattening or head slicing before encoding,
# mirroring the hook shapes handled in sae_lens.evals.get_recons_loss.
has_head_dim_key_substrings = ["hook_q", "hook_k", "hook_v", "hook_z"]


def logit_diff_effect_sparsity(logit_diff: torch.Tensor) -> float:
    """Effective fraction of logits affected by an ablation.

    Subtracts the per-token median from ``logit_diff`` of shape
    (n_tokens, vocab_size), then returns (L1 / L2)^2 normalized by the number
    of entries. The result lies in [0, 1]: 0 for a constant shift (which
    cannot affect post-softmax probabilities) and 1 when the centered
    differences are spread as flatly as possible.
    """
    centered = logit_diff - logit_diff.median(dim=-1, keepdim=True).values
    l1_norm = centered.abs().sum()
    l2_norm = centered.pow(2).sum().sqrt()
    if l2_norm == 0:
        return 0.0
    return (l1_norm / l2_norm).pow(2).item() / centered.numel()


def _make_sae_reconstruction_hook(
    sae: SAE[SAEConfig],
    activation_scaler: ActivationScaler,
    hook_name: str,
    head_index: int | None,
    mask: torch.Tensor,
):
    """Build a hook replacing activations with their SAE reconstruction.

    The hook takes keyword arguments (bound via ``functools.partial``):
    ``ablation_site`` to zero one latent at one (batch_index, position_index,
    latent_index) site before decoding, and ``captured_latents`` to collect
    the encoded latents of shape (batch_size, context_size, d_sae).
    """

    def reconstruction_hook(
        activations: torch.Tensor,
        hook: Any,  # noqa: ARG001
        ablation_site: tuple[int, int, int] | None = None,
        captured_latents: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        original_device = activations.device
        activations = activations.to(sae.device)
        activations = activation_scaler.scale(activations)

        has_head_dim = any(s in hook_name for s in has_head_dim_key_substrings)
        if has_head_dim and head_index is not None:
            latents = sae.encode(activations[:, :, head_index])
        elif has_head_dim:
            latents = sae.encode(activations.flatten(-2, -1))
        else:
            latents = sae.encode(activations)

        if captured_latents is not None:
            captured_latents.append(latents.detach().clone())

        if ablation_site is not None:
            latents[ablation_site] = 0.0

        new_activations = sae.decode(latents).to(activations.dtype)
        if has_head_dim and head_index is not None:
            activations[:, :, head_index] = new_activations
            new_activations = activation_scaler.unscale(activations)
        elif has_head_dim:
            new_activations = activation_scaler.unscale(
                new_activations.reshape(activations.shape)
            )
        else:
            new_activations = activation_scaler.unscale(new_activations)
            new_activations = torch.where(
                mask[..., None], new_activations, activations
            )

        return new_activations.to(original_device)

    return reconstruction_hook


def _select_ablation_sites(
    latents: torch.Tensor,
    mask: torch.Tensor,
    max_ablation_sites: int,
) -> list[tuple[int, int, int]]:
    """Pick the (batch_index, position_index, latent_index) sites to ablate.

    Sites are the largest-magnitude active latents at unmasked positions, so
    selection is deterministic.
    """
    candidate_latents = latents * mask[..., None].to(latents.dtype)
    n_candidates = int(candidate_latents.count_nonzero().item())
    n_sites = min(max_ablation_sites, n_candidates)
    if n_sites == 0:
        return []
    top_indices = torch.topk(candidate_latents.flatten(), n_sites).indices
    site_indices = torch.unravel_index(top_indices, latents.shape)
    return list(zip(*(index.tolist() for index in site_indices), strict=True))


@torch.no_grad()
def get_ablation_effect_sparsity(
    sae: SAE[SAEConfig],
    model: HookedRootModule,
    activation_scaler: ActivationScaler,
    batch_tokens: torch.Tensor,
    max_ablation_sites: int = 32,
    n_future_tokens: int = 16,
    ignore_tokens: list[int] | None = None,
    model_kwargs: Mapping[str, Any] = {},
) -> dict[str, Any]:
    """Sparsity of downstream logit effects of ablating individual latents.

    Runs one forward pass with the SAE reconstruction in place to get baseline
    logits and the encoded latents, then one forward pass per ablation site
    with that latent zeroed, summarizing each site's logit differences over
    the ablated position and the following ``n_future_tokens - 1`` positions
    with ``logit_diff_effect_sparsity``. Returns the mean over sites as
    ``ablation_effect_sparsity`` plus the number of sites evaluated, or an
    empty dict if no latent is active on the batch.
    """
    hook_name = sae.cfg.metadata.hook_name
    head_index = sae.cfg.metadata.hook_head_index
    if hook_name is None:
        raise ValueError("hook_name must be provided")
    if max_ablation_sites <= 0:
        raise ValueError("max_ablation_sites must be > 0")

    if ignore_tokens:
        mask = torch.logical_not(
            torch.any(
                torch.stack([batch_tokens == token for token in ignore_tokens], dim=0),
                dim=0,
            )
        )
    else:
        mask = torch.ones_like(batch_tokens, dtype=torch.bool)
    mask = mask.to(sae.device)

    reconstruction_hook = _make_sae_reconstruction_hook(
        sae, activation_scaler, hook_name, head_index, mask
    )

    captured_latents: list[torch.Tensor] = []
    baseline_logits = model.run_with_hooks(
        batch_tokens,
        return_type="logits",
        fwd_hooks=[
            (hook_name, partial(reconstruction_hook, captured_latents=captured_latents))
        ],
        **model_kwargs,
    )
    if not captured_latents:
        raise ValueError(f"Hook {hook_name} did not fire during the forward pass.")

    sites = _select_ablation_sites(captured_latents[0], mask, max_ablation_sites)
    if not sites:
        return {}

    sparsity_sum = 0.0
    for site in sites:
        ablated_logits = model.run_with_hooks(
            batch_tokens,
            return_type="logits",
            fwd_hooks=[(hook_name, partial(reconstruction_hook, ablation_site=site))],
            **model_kwargs,
        )
        batch_index, position_index, _ = site
        logit_diff = (
            ablated_logits[
                batch_index, position_index : position_index + n_future_tokens
            ]
            - baseline_logits[
                batch_index, position_index : position_index + n_future_tokens
            ]
        )
        sparsity_sum += logit_diff_effect_sparsity(logit_diff)

    return {
        "ablation_effect_sparsity": sparsity_sum / len(sites),
        "ablation_effect_sparsity_num_sites": len(sites),
    }


@torch.no_grad()
def get_ablation_effect_sparsity_metrics(
    sae: SAE[SAEConfig],
    model: HookedRootModule,
    activation_store: ActivationsStore,
    activation_scaler: ActivationScaler,
    n_batches: int,
    eval_batch_size_prompts: int,
    max_ablation_sites_per_batch: int = 32,
    n_future_tokens: int = 16,
    ignore_tokens: list[int] | None = None,
    model_kwargs: Mapping[str, Any] = {},
) -> dict[str, Any]:
    """Ablation effect sparsity averaged over batches from an ActivationsStore.

    Draws ``n_batches`` batches of tokens from the store and aggregates
    ``get_ablation_effect_sparsity`` over every ablation site, weighting each
    site equally.
    """
    sparsity_sum = 0.0
    num_sites = 0
    for _ in range(n_batches):
        batch_tokens = activation_store.get_batch_tokens(eval_batch_size_prompts)
        batch_metrics = get_ablation_effect_sparsity(
            sae=sae,
            model=model,
            activation_scaler=activation_scaler,
            batch_tokens=batch_tokens,
            max_ablation_sites=max_ablation_sites_per_batch,
            n_future_tokens=n_future_tokens,
            ignore_tokens=ignore_tokens,
            model_kwargs=model_kwargs,
        )
        if batch_metrics:
            sparsity_sum += (
                batch_metrics["ablation_effect_sparsity"]
                * batch_metrics["ablation_effect_sparsity_num_sites"]
            )
            num_sites += batch_metrics["ablation_effect_sparsity_num_sites"]

    if num_sites == 0:
        return {}
    return {
        "ablation_effect_sparsity": sparsity_sum / num_sites,
        "ablation_effect_sparsity_num_sites": num_sites,
    }
