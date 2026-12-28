"""Unsupervised per-feature characterization of SAE activations.

Adapted from the Zeitgeist framework of "Finding the Zeitgeist in Time Series
Foundation Models" (https://arxiv.org/abs/2612.39630), which structures the
latent space of SAEs trained on time series foundation models with an
unsupervised atlas of per-feature characterizations. The model-agnostic axes
of that atlas are ported here to language-model token activations, emitted in
the same ``feature_metric_dict`` shape as
``sae_lens.evals.get_sparsity_and_variance_metrics`` so they can be merged
into the existing per-feature eval pathway:

- ``feature_density``: fraction of tokens on which the feature fires
  (activation > 0), matching the evals metric of the same name.
- ``positional_affinity``: activation-strength-weighted mean token position,
  normalized to [0, 1] (0 = start of context, 1 = final token).
- ``locality``: mean length in tokens of maximal contiguous firing runs along
  the context axis; values near 1 indicate single-token (local) features,
  large values sustained or context-wide features.
- ``geometricity``: mean cosine similarity between the SAE-input vectors at
  firing positions and their centroid, i.e. how tightly the contexts a
  feature fires on cluster in activation space.

A feature fires on a token when its activation there is positive. Features
that never fire report NaN for every axis except ``feature_density`` (which
is 0), matching the dead-feature behaviour of
``consistent_activation_heuristic`` in evals.

The time-series-specific machinery of the paper (TSFM adapters, the synthetic
pattern corpus, GIFT-Eval degradation probes, LLM-generated captions and the
activation-steering experiments) is intentionally out of scope.
"""

from collections.abc import Mapping
from typing import Any

import einops
import torch
from transformer_lens.HookedTransformer import HookedRootModule
from tqdm.auto import tqdm

from sae_lens.saes.sae import SAE, SAEConfig
from sae_lens.training.activation_scaler import ActivationScaler
from sae_lens.training.activations_store import ActivationsStore
from sae_lens.util import extract_stop_at_layer_from_tlens_hook_name


class FeatureCharacterization:
    """Streaming calculator for per-feature characterization metrics.

    Accumulates batches of feature activations of shape
    (batch_size, context_size, d_sae) together with the SAE-input activations
    they were encoded from of shape (batch_size, context_size, d_in), then
    derives one value per feature for each characterization axis. Batches may
    have different sizes and land on different devices.

    Masked-out tokens (e.g. special tokens) are treated as non-firing and
    break contiguous firing runs.
    """

    def __init__(self) -> None:
        self.firing_count: torch.Tensor | None = None
        self.run_count: torch.Tensor | None = None
        self.act_weight_sum: torch.Tensor | None = None
        self.weighted_pos_sum: torch.Tensor | None = None
        self.sum_hidden: torch.Tensor | None = None
        self.sum_hidden_normed: torch.Tensor | None = None
        self.total_tokens = 0

    @torch.no_grad()
    def add_batch(
        self,
        feature_acts: torch.Tensor,
        hidden_acts: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> None:
        """Add a batch of (batch_size, context_size, d_sae) feature activations,
        the (batch_size, context_size, d_in) SAE-input activations they were
        encoded from, and an optional (batch_size, context_size) bool mask of
        tokens to include.
        """
        if feature_acts.shape[:2] != hidden_acts.shape[:2]:
            raise ValueError(
                "feature_acts and hidden_acts must agree on their leading "
                f"(batch_size, context_size) shape, got {feature_acts.shape[:2]} "
                f"and {hidden_acts.shape[:2]}."
            )
        hidden_acts = hidden_acts.to(feature_acts.device)
        batch_size, context_size, d_sae = feature_acts.shape
        if mask is None:
            mask = torch.ones(batch_size, context_size, dtype=torch.bool)

        masked_acts = feature_acts * mask.to(feature_acts.device).unsqueeze(-1)
        firing = masked_acts > 0
        weights = torch.relu(masked_acts)

        if self.firing_count is None:
            self.firing_count = torch.zeros(d_sae, device=feature_acts.device)
            self.run_count = torch.zeros(d_sae, device=feature_acts.device)
            self.act_weight_sum = torch.zeros(d_sae, device=feature_acts.device)
            self.weighted_pos_sum = torch.zeros(d_sae, device=feature_acts.device)
            self.sum_hidden = torch.zeros(
                d_sae, hidden_acts.shape[-1], device=feature_acts.device
            )
            self.sum_hidden_normed = torch.zeros_like(self.sum_hidden)

        # A run starts wherever a token fires but the previous token of the
        # same context does not; the zero pad makes position 0 a start.
        shifted_firing = torch.cat(
            [torch.zeros_like(firing[:, :1]), firing[:, :-1]], dim=1
        )
        starts = firing & ~shifted_firing

        positions = torch.arange(
            context_size, device=feature_acts.device, dtype=feature_acts.dtype
        )
        positions = positions / max(context_size - 1, 1)

        firing_float = firing.to(feature_acts.dtype)
        self.firing_count += firing_float.sum(dim=(0, 1))
        self.run_count += starts.sum(dim=(0, 1)).to(self.run_count.dtype)
        self.act_weight_sum += weights.sum(dim=(0, 1))
        self.weighted_pos_sum += einops.einsum(weights, positions, "b ctx s, ctx -> s")
        self.sum_hidden += einops.einsum(
            firing_float, hidden_acts, "b ctx s, b ctx d -> s d"
        )
        hidden_norms = hidden_acts.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        hidden_normed = hidden_acts / hidden_norms
        self.sum_hidden_normed += einops.einsum(
            firing_float, hidden_normed, "b ctx s, b ctx d -> s d"
        )
        self.total_tokens += int(mask.sum())

    def compute(self) -> dict[str, list[float]]:
        """Return one list of length d_sae per characterization axis."""
        if (
            self.firing_count is None
            or self.run_count is None
            or self.act_weight_sum is None
            or self.weighted_pos_sum is None
            or self.sum_hidden is None
            or self.sum_hidden_normed is None
        ):
            raise ValueError("No batches were added.")

        positional_affinity = self.weighted_pos_sum / self.act_weight_sum
        locality = self.firing_count / self.run_count
        centroid_norm = self.sum_hidden.norm(dim=-1)
        # mean_i cos(v_i, centroid) reduces to (S_normed . S_raw) /
        # (count * ||S_raw||) where S_raw / S_normed sum the raw / unit-norm
        # hidden vectors over firing positions. A firing feature whose firing
        # contexts cancel out (centroid ~ 0) scores 0: no geometric structure.
        geometricity = (self.sum_hidden_normed * self.sum_hidden).sum(dim=-1) / (
            self.firing_count * centroid_norm.clamp_min(1e-8)
        )
        geometricity = torch.where(
            self.firing_count > 0,
            geometricity,
            torch.full_like(geometricity, float("nan")),
        )
        return {
            "feature_density": (self.firing_count / self.total_tokens).tolist(),
            "positional_affinity": positional_affinity.tolist(),
            "locality": locality.tolist(),
            "geometricity": geometricity.tolist(),
        }


def characterize_features(
    feature_acts: torch.Tensor,
    hidden_acts: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> dict[str, list[float]]:
    """Characterize features from a single batch of activations.

    Args:
        feature_acts: (batch_size, context_size, d_sae) feature activations.
        hidden_acts: (batch_size, context_size, d_in) SAE-input activations.
        mask: optional (batch_size, context_size) bool tensor of tokens to
            include.
    """
    calculator = FeatureCharacterization()
    calculator.add_batch(feature_acts, hidden_acts, mask)
    return calculator.compute()


def get_feature_characterization_metrics(
    sae: SAE[SAEConfig],
    model: HookedRootModule,
    activation_store: ActivationsStore,
    activation_scaler: ActivationScaler,
    n_batches: int,
    eval_batch_size_prompts: int,
    model_kwargs: Mapping[str, Any] = {},
    ignore_tokens: list[int] | None = None,
    verbose: bool = False,
) -> dict[str, list[float]]:
    """Collect SAE activations over eval batches and characterize every feature.

    Mirrors the activation-collection loop of
    ``sae_lens.evals.get_sparsity_and_variance_metrics`` and returns the
    per-feature characterization metrics in the same ``feature_metric_dict``
    shape, so the two result dicts can be merged key-wise. Geometricity is
    measured in the SAE's input space (the activation fed to ``sae.encode``).
    """
    hook_name = sae.cfg.metadata.hook_name
    hook_head_index = sae.cfg.metadata.hook_head_index

    # turn off hook_z reshaping mode if it's on, and restore it after evals
    if "hook_z" in hook_name:
        previous_hook_z_reshaping_mode = sae.hook_z_reshaping_mode
        sae.turn_off_forward_pass_hook_z_reshaping()
    else:
        previous_hook_z_reshaping_mode = None

    calculator = FeatureCharacterization()
    batch_iter = range(n_batches)
    if verbose:
        batch_iter = tqdm(
            batch_iter, desc="Feature Characterization Batches", leave=False
        )

    for _ in batch_iter:
        batch_tokens = activation_store.get_batch_tokens(eval_batch_size_prompts)
        if ignore_tokens:
            mask = torch.logical_not(
                torch.any(
                    torch.stack(
                        [batch_tokens == token for token in ignore_tokens], dim=0
                    ),
                    dim=0,
                )
            )
        else:
            mask = torch.ones_like(batch_tokens, dtype=torch.bool)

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

        # normalise if necessary (necessary in training only, otherwise we
        # should fold the scaling in)
        original_act_scaled = activation_scaler.scale(original_act)
        sae_feature_activations = sae.encode(original_act_scaled.to(sae.device))
        if sae_feature_activations.is_sparse:
            sae_feature_activations = sae_feature_activations.to_dense()
        del cache

        calculator.add_batch(sae_feature_activations, original_act_scaled, mask)

    if "hook_z" in hook_name and previous_hook_z_reshaping_mode:
        sae.turn_on_forward_pass_hook_z_reshaping()

    return calculator.compute()
