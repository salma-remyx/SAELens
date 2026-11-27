"""
Measuring whether feature ablations carry across sparse autoencoder seeds.

Two SAEs trained on the same activation site with different random seeds learn
different features. Matching them one-to-one by decoder direction agreement
pairs features that point alike, but matched features can respond to different
inputs, so removing them can change the model differently.

This module implements the carry test of "Carrying Feature Ablations Across
Sparse Autoencoder Seeds" (https://arxiv.org/abs/2611.34637): remove a feature
from one SAE and, separately, its match from the other, then compare the
changes this induces in the model's output on the same held-out tokens. When
the second change nearly reproduces the first, the removal carries across
seeds, and the fraction of matched pairs that carry measures how consistent
the two SAEs' features really are.

The paper's vision-encoder setting is adapted to SAELens language models:
ablations run through `HookedSAETransformer.run_with_hooks_with_saes` with a
hook on the attached SAE's `hook_sae_acts_post` feature activations, so the
compared changes are logit changes. Matched pairs are also scored by how
similarly the two features fire on the evaluation tokens, a cheap screen of
their layer contributions; the paper finds this screen imperfect, so the
output-level carry measurement remains the primary result.
"""

from dataclasses import dataclass
from typing import Any

import torch
from scipy.optimize import linear_sum_assignment

from sae_lens.analysis.hooked_sae_transformer import HookedSAETransformer
from sae_lens.saes.sae import SAE
from sae_lens.util import cosine_similarities

_MIN_CHANGE_NORM = 1e-6
"""Removals whose flattened logit change has a norm below this leave the output unchanged."""


@dataclass
class FeatureMatches:
    """One-to-one matching between the features of two SAEs."""

    feature_a: torch.Tensor
    """(num_pairs,) indices of the matched features in the first SAE."""

    feature_b: torch.Tensor
    """(num_pairs,) indices of the matched features in the second SAE."""

    direction_cosine: torch.Tensor
    """(num_pairs,) cosine similarity between each pair's decoder directions."""


@dataclass
class AblationCarryResult:
    """Outcome of the cross-seed ablation carry test."""

    feature_a: torch.Tensor
    """(num_pairs,) indices of the matched features in the first SAE."""

    feature_b: torch.Tensor
    """(num_pairs,) indices of the matched features in the second SAE."""

    direction_cosine: torch.Tensor
    """(num_pairs,) cosine similarity between each pair's decoder directions."""

    response_cosine: torch.Tensor
    """(num_pairs,) cosine similarity between the matched features' activation patterns on the evaluation tokens."""

    carry_cosine: torch.Tensor
    """(num_pairs,) cosine similarity between the logit changes induced by removing each feature and its match."""

    carried: torch.Tensor
    """(num_pairs,) whether both removals change the output and the second change reproduces the first."""

    no_effect: torch.Tensor
    """(num_pairs,) whether neither removal changes the output; such pairs are excluded from the carry fraction."""

    tolerance: float
    """Cosine similarity at or above which a removal is said to carry."""

    carry_fraction: float
    """Fraction of scored pairs (those with an effect on at least one side) whose removal carries."""


def _rowwise_cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Return (num_rows,) cosine similarities between corresponding rows of (num_rows, d) tensors."""
    denom = (a.norm(dim=1) * b.norm(dim=1)).clamp(min=1e-8)
    return (a * b).sum(dim=1) / denom


def _pair_direction_cosines(
    sae_a: SAE[Any],
    sae_b: SAE[Any],
    feature_a: torch.Tensor,
    feature_b: torch.Tensor,
) -> torch.Tensor:
    """Return (num_pairs,) cosine similarity between each matched pair's decoder directions."""
    directions_a = sae_a.W_dec.detach()[feature_a.to(sae_a.W_dec.device)]
    directions_b = sae_b.W_dec.detach()[feature_b.to(sae_b.W_dec.device)]
    return _rowwise_cosine(directions_a, directions_b)


def match_sae_features(sae_a: SAE[Any], sae_b: SAE[Any]) -> FeatureMatches:
    """
    Match the features of two SAEs one-to-one by decoder direction agreement.

    Uses Hungarian assignment on decoder-direction cosine similarities, the
    matching step behind `mean_correlation_coefficient` in
    `sae_lens.synthetic.evals`, but keeping the matched pairs instead of
    reducing them to a score, and using signed rather than absolute
    similarities: an anti-aligned pair writes to the site in opposite
    directions, so its removals cannot reproduce each other.

    Args:
        sae_a: The first SAE.
        sae_b: The second SAE, trained on (or loaded for) the same activation
            site as sae_a.

    Returns:
        FeatureMatches with min(d_sae_a, d_sae_b) pairs.
    """
    cos_sim = cosine_similarities(sae_a.W_dec.detach(), sae_b.W_dec.detach())
    row_ind, col_ind = linear_sum_assignment((1 - cos_sim).cpu().numpy())
    device = sae_a.W_dec.device
    feature_a = torch.as_tensor(row_ind, dtype=torch.long, device=device)
    feature_b = torch.as_tensor(col_ind, dtype=torch.long, device=device)
    return FeatureMatches(
        feature_a=feature_a,
        feature_b=feature_b,
        direction_cosine=_pair_direction_cosines(sae_a, sae_b, feature_a, feature_b),
    )


def _sae_acts_post_hook_name(sae: SAE[Any]) -> str:
    """Return the full hook path of the attached SAE's post-activation features."""
    return f"{sae.cfg.metadata.hook_name}.hook_sae_acts_post"


def _logits(output: Any) -> torch.Tensor:
    """Extract the logits tensor from a model output."""
    if not isinstance(output, torch.Tensor):
        output = output[0]
    return output


def _baseline(
    model: HookedSAETransformer,
    sae: SAE[Any],
    tokens: str | list[str] | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the logits with the SAE attached, plus its feature activations on the tokens."""
    recorded: list[torch.Tensor] = []

    def record_acts(acts: torch.Tensor, hook: Any) -> None:  # noqa: ARG001
        recorded.append(acts.detach().clone())

    output = model.run_with_hooks_with_saes(
        tokens,
        saes=[sae],
        fwd_hooks=[(_sae_acts_post_hook_name(sae), record_acts)],
    )
    return _logits(output), recorded[0]


def _ablation_change(
    model: HookedSAETransformer,
    sae: SAE[Any],
    tokens: str | list[str] | torch.Tensor,
    baseline_logits: torch.Tensor,
    feature_idx: int,
) -> torch.Tensor:
    """Return the flattened logit change from removing one SAE feature."""

    def zero_feature(acts: torch.Tensor, hook: Any) -> torch.Tensor:  # noqa: ARG001
        ablated = acts.clone()
        ablated[..., feature_idx] = 0.0
        return ablated

    output = model.run_with_hooks_with_saes(
        tokens,
        saes=[sae],
        fwd_hooks=[(_sae_acts_post_hook_name(sae), zero_feature)],
    )
    return (_logits(output) - baseline_logits).flatten()


@torch.no_grad()
def measure_ablation_carry(
    model: HookedSAETransformer,
    sae_a: SAE[Any],
    sae_b: SAE[Any],
    tokens: str | list[str] | torch.Tensor,
    matches: FeatureMatches | None = None,
    tolerance: float = 0.9,
) -> AblationCarryResult:
    """
    Measure how often removing a matched feature reproduces removing its match.

    For each matched pair (i, j), runs the model once per SAE with the feature
    zeroed at the attached SAE's post-activation hook and compares the induced
    logit change against the baseline run with that SAE attached. The removal
    carries when the second change reproduces the first, i.e. their cosine
    similarity is at least `tolerance` and both removals actually changed the
    output. Pairs where neither removal changes the output (features inactive
    on the evaluation tokens) are flagged in `no_effect` and excluded from the
    carry fraction.

    Passing a shuffled `FeatureMatches` runs the paper's control: matches
    shuffled among trained features give a carry fraction of zero, as do SAEs
    whose directions stay random.

    Args:
        model: The model both SAEs reconstruct; must return logits for `tokens`.
        sae_a: The first SAE.
        sae_b: The second SAE, attached at the same activation site as sae_a.
        tokens: Held-out evaluation input, forwarded through the model as-is.
        matches: Matched pairs to score. If None, computed from decoder
            directions with `match_sae_features`.
        tolerance: Cosine similarity at or above which a removal carries.

    Returns:
        AblationCarryResult with per-pair scores and the carry fraction.
    """
    if sae_a.cfg.metadata.hook_name != sae_b.cfg.metadata.hook_name:
        raise ValueError(
            "Both SAEs must be attached at the same activation site, got "
            f"{sae_a.cfg.metadata.hook_name} and {sae_b.cfg.metadata.hook_name}."
        )
    if matches is None:
        matches = match_sae_features(sae_a, sae_b)

    logits_a, acts_a = _baseline(model, sae_a, tokens)
    logits_b, acts_b = _baseline(model, sae_b, tokens)

    num_pairs = int(matches.feature_a.shape[0])
    dots: list[torch.Tensor] = []
    change_norms_a: list[torch.Tensor] = []
    change_norms_b: list[torch.Tensor] = []
    for pair in range(num_pairs):
        change_a = _ablation_change(
            model, sae_a, tokens, logits_a, int(matches.feature_a[pair])
        )
        change_b = _ablation_change(
            model, sae_b, tokens, logits_b, int(matches.feature_b[pair])
        )
        dots.append((change_a * change_b).sum())
        change_norms_a.append(change_a.norm())
        change_norms_b.append(change_b.norm())

    norm_a = torch.stack(change_norms_a)
    norm_b = torch.stack(change_norms_b)
    carry_cosine = torch.stack(dots) / (norm_a * norm_b).clamp(min=1e-8)

    patterns_a = acts_a[..., matches.feature_a.to(acts_a.device)].flatten(0, 1).t()
    patterns_b = acts_b[..., matches.feature_b.to(acts_b.device)].flatten(0, 1).t()
    response_cosine = _rowwise_cosine(patterns_a, patterns_b)

    no_effect = (norm_a <= _MIN_CHANGE_NORM) & (norm_b <= _MIN_CHANGE_NORM)
    carried = (
        (carry_cosine >= tolerance)
        & (norm_a > _MIN_CHANGE_NORM)
        & (norm_b > _MIN_CHANGE_NORM)
    )
    num_scored = int((~no_effect).sum().item())
    num_carried = int(carried.sum().item())
    carry_fraction = num_carried / num_scored if num_scored > 0 else 0.0

    return AblationCarryResult(
        feature_a=matches.feature_a,
        feature_b=matches.feature_b,
        direction_cosine=_pair_direction_cosines(
            sae_a, sae_b, matches.feature_a, matches.feature_b
        ),
        response_cosine=response_cosine,
        carry_cosine=carry_cosine,
        carried=carried,
        no_effect=no_effect,
        tolerance=tolerance,
        carry_fraction=carry_fraction,
    )
