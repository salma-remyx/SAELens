"""Position-wise causal ablation of SAE features with matched random controls.

Adapted from "Sparse Autoencoder Features Causally Influence Active-Site Token
Predictions" (arXiv:2612.07896), which trains a TopK SAE on an intermediate
layer of ESM-2 and shows that ablating features which localize to annotated
active sites selectively degrades predictions at those sites, while matched
random feature controls have no comparable effect.

This module ports that causal-intervention protocol to any model loaded as a
HookedSAETransformer. The caller chooses the features and token positions of
interest (the paper derives them from domain annotations), and this module
measures their causal role: it zeroes the chosen feature activations at the
chosen positions through the model's SAE-attached forward pass and compares
the change in next-token log-probabilities against randomly sampled control
features that are active at the same positions. A clearly negative
ablation_effect next to a near-zero control_effect_mean is the paper's
signature of features that causally drive the model's predictions.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from transformer_lens.hook_points import HookPoint

from sae_lens.analysis.hooked_sae_transformer import HookedSAETransformer
from sae_lens.saes.sae import SAE


@dataclass
class FeatureAblationComparison:
    """Causal effect of ablating target features, compared to matched controls.

    Attributes:
        baseline_log_probs: (num_positions,) log-probability of the observed
            next token at each position, with the SAE attached but no ablation.
        ablated_log_probs: (num_positions,) same quantities with the target
            features ablated at the given positions.
        control_log_probs: (num_control_sets, num_positions) same quantities
            with matched random control features ablated instead.
    """

    baseline_log_probs: torch.Tensor
    ablated_log_probs: torch.Tensor
    control_log_probs: torch.Tensor

    @property
    def ablation_effect(self) -> torch.Tensor:
        """(num_positions,) change in next-token log-prob from the target ablation (negative = degraded)."""
        return self.ablated_log_probs - self.baseline_log_probs

    @property
    def control_effect_mean(self) -> torch.Tensor:
        """(num_positions,) mean change in next-token log-prob from control ablations."""
        return self.control_log_probs.mean(dim=0) - self.baseline_log_probs

    @property
    def selectivity(self) -> torch.Tensor:
        """(num_positions,) extra degradation caused by the target features relative to controls."""
        return self.control_effect_mean - self.ablation_effect


def make_feature_ablation_hook(
    feature_indices: Sequence[int], positions: Sequence[int]
) -> Callable[[torch.Tensor, HookPoint], torch.Tensor | None]:
    """Build a hook that zeroes the given features at the given positions.

    Args:
        feature_indices: indices of SAE features to ablate.
        positions: sequence positions at which to ablate them.

    Returns:
        A hook function for `hook_sae_acts_post`, which receives feature
        activations of shape (batch, seq, num_features) and returns a copy
        with the requested (position, feature) coordinates zeroed. Attach it
        to `"{hook_name}.hook_sae_acts_post"` via `run_with_hooks_with_saes`.
    """
    feature_idx = torch.as_tensor(list(feature_indices), dtype=torch.long)
    position_idx = torch.as_tensor(list(positions), dtype=torch.long)

    def ablate_features(
        acts: torch.Tensor, hook: HookPoint  # noqa: ARG001
    ) -> torch.Tensor:
        keep = torch.ones(acts.shape[-1], dtype=acts.dtype, device=acts.device)
        keep[feature_idx] = 0.0
        ablated = acts.clone()
        ablated[:, position_idx] = acts[:, position_idx] * keep
        return ablated

    return ablate_features


def top_features_at_positions(
    feature_acts: torch.Tensor, positions: Sequence[int], k: int
) -> torch.Tensor:
    """Return the k features with the highest total activation at the given positions.

    Args:
        feature_acts: feature activations of shape (seq, num_features).
        positions: sequence positions of interest.
        k: number of features to return.

    Returns:
        Tensor of shape (k,) of feature indices, ordered by descending total
        activation across the given positions.
    """
    position_idx = torch.as_tensor(list(positions), dtype=torch.long)
    totals = feature_acts[position_idx].sum(dim=0)
    return totals.topk(k).indices


def sample_matched_control_features(
    feature_acts: torch.Tensor,
    feature_indices: Sequence[int],
    positions: Sequence[int],
    num_control_sets: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample control feature sets matched to the target features.

    Controls are drawn uniformly (without replacement within a set) from
    features that are active at the given positions, excluding the target
    features themselves. Sampling among co-active features matches each
    control set to the target set on activation support, the text-model
    analogue of the matched random controls used in the source paper.

    Args:
        feature_acts: feature activations of shape (seq, num_features).
        feature_indices: target features that controls must not include.
        positions: sequence positions used to determine which features are active.
        num_control_sets: number of independent control sets to draw.
        generator: optional torch.Generator for reproducible sampling.

    Returns:
        Tensor of shape (num_control_sets, len(feature_indices)) of control
        feature indices.
    """
    position_idx = torch.as_tensor(list(positions), dtype=torch.long)
    target = torch.as_tensor(list(feature_indices), dtype=torch.long)
    active = feature_acts[position_idx].abs().sum(dim=0) > 0
    active[target] = False
    candidates = active.nonzero().flatten()
    if candidates.numel() < target.numel():
        raise ValueError(
            f"Only {candidates.numel()} active non-target features available "
            f"for {target.numel()} control features per set."
        )
    control_sets = []
    for _ in range(num_control_sets):
        perm = torch.randperm(candidates.numel(), generator=generator)
        control_sets.append(candidates[perm[: target.numel()]])
    return torch.stack(control_sets)


def _as_logits(output: torch.Tensor | tuple[torch.Tensor, Any]) -> torch.Tensor:
    if isinstance(output, tuple):
        return output[0]
    return output


def _next_token_log_probs(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    position_idx: torch.Tensor,
) -> torch.Tensor:
    log_probs = torch.log_softmax(logits[0].float(), dim=-1)
    return log_probs[position_idx, token_ids[position_idx + 1]]


def _ablated_log_probs(
    model: HookedSAETransformer,
    sae: SAE[Any],
    batch_tokens: torch.Tensor,
    token_ids: torch.Tensor,
    position_idx: torch.Tensor,
    feature_indices: Sequence[int],
    acts_hook_name: str,
) -> torch.Tensor:
    output = model.run_with_hooks_with_saes(
        batch_tokens,
        saes=[sae],
        fwd_hooks=[
            (
                acts_hook_name,
                make_feature_ablation_hook(feature_indices, position_idx.tolist()),
            )
        ],
    )
    return _next_token_log_probs(_as_logits(output), token_ids, position_idx)


def compare_feature_ablation_with_controls(
    model: HookedSAETransformer,
    sae: SAE[Any],
    tokens: torch.Tensor,
    feature_indices: Sequence[int],
    positions: Sequence[int],
    num_control_sets: int = 10,
    generator: torch.Generator | None = None,
) -> FeatureAblationComparison:
    """Measure the causal effect of features at positions, against matched controls.

    Runs the protocol of the source paper: a baseline forward pass with the
    SAE attached, a pass with the target features ablated at the given
    positions, and one pass per matched random control set. Each pass yields
    the log-probability the model assigns to the observed next token at each
    position, so the returned tensors support the paper's comparison of real
    ablations against matched random controls.

    Args:
        model: model whose SAE-attached forward pass is intervened on.
        sae: SAE to attach (its `hook_name` metadata selects the attachment site).
        tokens: token ids of a single sequence, of shape (seq,) or (1, seq).
        feature_indices: SAE features to ablate.
        positions: sequence positions at which to ablate them; each must have
            a following token to predict.
        num_control_sets: number of matched random control sets to run.
        generator: optional torch.Generator for reproducible control sampling.

    Returns:
        A FeatureAblationComparison with per-position log-probabilities.
    """
    batch_tokens = tokens if tokens.dim() == 2 else tokens.unsqueeze(0)
    if batch_tokens.shape[0] != 1:
        raise ValueError(
            "tokens must be a single sequence of shape (seq,) or (1, seq)."
        )
    token_ids = batch_tokens[0]
    position_idx = torch.as_tensor(list(positions), dtype=torch.long)
    feature_idx = torch.as_tensor(list(feature_indices), dtype=torch.long)
    if position_idx.numel() == 0 or feature_idx.numel() == 0:
        raise ValueError("feature_indices and positions must both be non-empty.")
    if num_control_sets < 1:
        raise ValueError("num_control_sets must be at least 1.")
    if (position_idx < 0).any() or (position_idx >= token_ids.numel() - 1).any():
        raise ValueError(
            "positions must be non-negative and each must have a following token."
        )
    acts_hook_name = str(sae.cfg.metadata.hook_name) + ".hook_sae_acts_post"

    output, cache = model.run_with_cache_with_saes(batch_tokens, saes=[sae])
    feature_acts = cache[acts_hook_name][0]
    if (feature_idx < 0).any() or (feature_idx >= feature_acts.shape[-1]).any():
        raise ValueError("feature_indices must be in range [0, num_features).")
    baseline = _next_token_log_probs(_as_logits(output), token_ids, position_idx)

    ablated = _ablated_log_probs(
        model,
        sae,
        batch_tokens,
        token_ids,
        position_idx,
        feature_idx.tolist(),
        acts_hook_name,
    )
    control_sets = sample_matched_control_features(
        feature_acts,
        feature_idx.tolist(),
        position_idx.tolist(),
        num_control_sets,
        generator=generator,
    )
    controls = torch.stack([
        _ablated_log_probs(
            model,
            sae,
            batch_tokens,
            token_ids,
            position_idx,
            cs.tolist(),
            acts_hook_name,
        )
        for cs in control_sets
    ])
    return FeatureAblationComparison(baseline, ablated, controls)
