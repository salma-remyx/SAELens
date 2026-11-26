"""
Measuring whether feature ablations carry across SAE training seeds.

Two sparse autoencoders trained on the same activation site with different
random seeds learn different features. Earlier work matches those features one
to one by decoder-direction agreement; this module tests whether a matched pair
is interchangeable under intervention: remove a feature from one SAE and,
separately, its match from the other, then compare the resulting changes in the
model's output on the same held-out inputs. When the second change nearly
reproduces the first, the removal carries across seeds. The fraction of matched
pairs that carry quantifies how reliable an ablation found in one training run
is when reused in another.

Adapted from "Carrying Feature Ablations Across Sparse Autoencoder Seeds"
(https://arxiv.org/abs/2611.34637), which measures this on vision encoders
(DINOv2 / SigLIP patch vectors). Here the same measurement runs on a text model
wrapped by `HookedSAETransformer`, removing single features at the
`hook_sae_acts_post` hook of an attached SAE and comparing logit changes on
held-out token sequences.

Typical use:

    carried = measure_ablation_carry(model, sae_a, sae_b, tokens)
    print(carried.carry_fraction)

The paper reports two nulls that should both stay near a zero carry fraction:
pass an untrained (randomly initialized) SAE as `sae_b`, whose directions stay
random, or set `shuffle_matches=True`, which permutes the matched partners
among the trained features of `sae_b`.

`ablation_layer_deltas` is the cheap screen discussed in the paper: the change
in the SAE's own reconstruction at the hooked site, which needs no model
forward pass. Evaluating it with `evaluate_carry` and comparing the verdicts
against the output-level evaluation shows which pairs the screen gets wrong:
pairs can be screened at the layer, but measuring the output detects errors
the screen misses.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from scipy.optimize import linear_sum_assignment

from sae_lens.analysis.hooked_sae_transformer import HookedSAETransformer
from sae_lens.saes.sae import SAE
from sae_lens.util import cosine_similarities

DEFAULT_CARRY_TOLERANCE = 0.5
"""Maximum relative error between two removal-induced output changes for a
removal to count as carrying across seeds."""

DEFAULT_MIN_DELTA_NORM = 0.0
"""Removals changing the output by at most this norm are treated as no-ops."""


@dataclass(frozen=True)
class FeatureMatch:
    """A one-to-one match between a feature of one SAE and a feature of another."""

    index_a: int
    """Index of the feature in the first SAE."""

    index_b: int
    """Index of the matched feature in the second SAE."""

    similarity: float
    """Absolute cosine similarity between the two decoder directions."""


@dataclass(frozen=True)
class PairCarry:
    """Carry verdict for one matched feature pair."""

    match: FeatureMatch
    """The matched pair this verdict belongs to."""

    cosine: float
    """Cosine similarity between the two removal-induced output changes."""

    relative_error: float
    """`||change_b - change_a|| / ||change_a||`; the pair carries if the second
    removal is more than a no-op and this is at most the tolerance."""

    carries: bool
    """Whether removing the matched feature reproduces the original removal."""

    evaluated: bool
    """Whether both removals changed the output at all. Pairs where neither
    removal does anything carry no signal and are excluded from the fraction."""


@dataclass(frozen=True)
class CarryEvaluation:
    """Carry verdicts for a set of matched feature pairs."""

    pairs: list[PairCarry]
    """One verdict per measured pair, in measurement order."""

    @property
    def num_evaluated(self) -> int:
        """Number of pairs where at least one removal changed the output."""
        return sum(pair.evaluated for pair in self.pairs)

    @property
    def carry_fraction(self) -> float:
        """Fraction of evaluated pairs whose removal carries across seeds.

        Zero when nothing was evaluated.
        """
        if self.num_evaluated == 0:
            return 0.0
        return sum(pair.carries for pair in self.pairs) / self.num_evaluated


def match_feature_directions(
    directions_a: torch.Tensor,
    directions_b: torch.Tensor,
) -> list[FeatureMatch]:
    """Match the features of two SAEs one-to-one by decoder-direction agreement.

    Follows the convention of `mean_correlation_coefficient`: an optimal
    one-to-one assignment (Hungarian algorithm) on absolute cosine similarity
    between decoder directions, so a feature and its negative count as a match.

    The assignment cost grows with the product of the two feature counts, so
    for wide SAEs match a subsample of features instead of all of them.

    Args:
        directions_a: Decoder directions of the first SAE, shape (num_features_a, d_in)
        directions_b: Decoder directions of the second SAE, shape (num_features_b, d_in)

    Returns:
        One match per assigned pair, ordered by feature index in `directions_a`.
    """
    cos_sim = cosine_similarities(directions_a.detach(), directions_b.detach()).abs()
    row_ind, col_ind = linear_sum_assignment(1 - cos_sim.cpu().numpy())
    return [
        FeatureMatch(int(i), int(j), float(cos_sim[i, j]))
        for i, j in zip(row_ind, col_ind)
    ]


def shuffled_matches(
    matches: list[FeatureMatch],
    directions_a: torch.Tensor,
    directions_b: torch.Tensor,
) -> list[FeatureMatch]:
    """Randomly permute the matched partners among the matched features.

    The post hoc control from the paper: keep the features of the first SAE and
    the pool of matched features of the second SAE, but assign the partners at
    random. Whatever carry fraction survives is chance level, so the pairs carry
    only as much as their true fraction exceeds this shuffled one.

    Args:
        matches: The matched pairs to shuffle.
        directions_a: Decoder directions of the first SAE, shape (num_features_a, d_in)
        directions_b: Decoder directions of the second SAE, shape (num_features_b, d_in)

    Returns:
        The shuffled matches, with similarities recomputed for the new pairs.
    """
    partners = [match.index_b for match in matches]
    order = torch.randperm(len(partners)).tolist()
    shuffled = []
    for match, position in zip(matches, order):
        partner = partners[position]
        similarity = cosine_similarities(
            directions_a[match.index_a : match.index_a + 1],
            directions_b[partner : partner + 1],
        )
        shuffled.append(FeatureMatch(match.index_a, partner, float(similarity.abs())))
    return shuffled


def ablation_layer_deltas(
    sae: SAE[Any],
    activations: torch.Tensor,
    feature_indices: Sequence[int] | None = None,
) -> torch.Tensor:
    """Changes in the SAE's own output caused by removing single features.

    The layer-level screen of the paper: for each feature, the reconstruction is
    recomputed with that feature's activation set to zero, and the change
    relative to the intact reconstruction is returned. This needs only
    activations at the SAE's input site, so it costs no model forward pass.

    Args:
        sae: The SAE whose features are removed. It should have no intervention
            hooks attached, since its own hooks fire during encoding.
        activations: Activations at the SAE's input site, on the SAE's device,
            of shape (batch, ..., d_in).
        feature_indices: Features to remove. Defaults to every feature.

    Returns:
        Tensor of shape (num_features, *activations.shape) where row `i` is the
        change (reconstruction with `feature_indices[i]` removed) minus (intact
        reconstruction).
    """
    if feature_indices is None:
        feature_indices = range(sae.cfg.d_sae)
    feature_indices = list(feature_indices)
    if not feature_indices:
        raise ValueError("feature_indices must name at least one feature.")
    with torch.no_grad():
        feature_acts = sae.encode(activations)
        reconstruction = sae.decode(feature_acts)
        deltas = []
        for index in feature_indices:
            ablated_acts = feature_acts.clone()
            ablated_acts[..., index] = 0.0
            deltas.append(sae.decode(ablated_acts) - reconstruction)
    return torch.stack(deltas)


def ablation_output_deltas(
    model: HookedSAETransformer,
    sae: SAE[Any],
    input_ids: torch.Tensor,
    feature_indices: Sequence[int] | None = None,
    **model_kwargs: Any,
) -> torch.Tensor:
    """Changes in the model's output caused by removing single SAE features.

    The output-level measurement of the paper. For each feature the model runs
    with the SAE attached (SAE-replacement forward pass) and that feature's
    activation set to zero at `hook_sae_acts_post`; the reported change is
    (ablated logits) minus (logits with the SAE intact). Unlike the layer screen
    this accounts for everything downstream of the hooked site, which is where
    matched pairs that look alike at the layer come apart.

    Each feature costs one forward pass, plus one baseline pass for the SAE.

    Args:
        model: Model exposing the hook named by the SAE's metadata.
        sae: The SAE whose features are removed. It is attached only for the
            duration of each forward pass.
        input_ids: Token ids the removals are measured on, shape (batch, seq_len).
        feature_indices: Features to remove. Defaults to every feature.
        **model_kwargs: Forwarded to the model forward pass.

    Returns:
        Tensor of shape (num_features, *logits_shape) where row `i` is the
        output change caused by removing `feature_indices[i]`.
    """
    if feature_indices is None:
        feature_indices = range(sae.cfg.d_sae)
    feature_indices = list(feature_indices)
    if not feature_indices:
        raise ValueError("feature_indices must name at least one feature.")
    output_hook = sae.cfg.metadata.hook_name_out or sae.cfg.metadata.hook_name
    acts_hook = f"{output_hook}.hook_sae_acts_post"
    with torch.no_grad():
        baseline = _logits(model.run_with_saes(input_ids, saes=[sae], **model_kwargs))
        deltas = []
        for index in feature_indices:
            ablated = model.run_with_hooks_with_saes(
                input_ids,
                saes=[sae],
                fwd_hooks=[(acts_hook, _feature_ablation_hook(index))],
                **model_kwargs,
            )
            deltas.append(_logits(ablated) - baseline)
    return torch.stack(deltas)


def evaluate_carry(
    deltas_a: torch.Tensor,
    deltas_b: torch.Tensor,
    matches: list[FeatureMatch],
    *,
    tolerance: float = DEFAULT_CARRY_TOLERANCE,
    min_delta_norm: float = DEFAULT_MIN_DELTA_NORM,
) -> CarryEvaluation:
    """Decide, per matched pair, whether a feature removal carries across seeds.

    A removal carries when the change from removing the matched feature of the
    second SAE does something at all (`||change_b|| > min_delta_norm`) and
    nearly reproduces the change from removing the feature of the first SAE:
    the relative error `||change_b - change_a|| / ||change_a||` is at most
    `tolerance`.

    Args:
        deltas_a: Removal-induced output changes of the first SAE, of shape
            (num_pairs, ...). Row `k` must be the change from removing
            `matches[k].index_a`.
        deltas_b: Removal-induced output changes of the second SAE, of shape
            (num_pairs, ...). Row `k` must be the change from removing
            `matches[k].index_b`.
        matches: The matched pairs, in the same row order as the deltas.
        tolerance: Maximum relative error for a removal to carry.
        min_delta_norm: Removals changing the output by at most this norm are
            no-ops. Pairs where both removals are no-ops carry no signal and are
            excluded from the fraction; their verdicts are reported as
            unevaluated.

    Returns:
        A `CarryEvaluation` holding one verdict per pair.
    """
    pairs = []
    for position, match in enumerate(matches):
        change_a = deltas_a[position].flatten().float()
        change_b = deltas_b[position].flatten().float()
        norm_a = float(change_a.norm())
        norm_b = float(change_b.norm())
        if norm_a <= min_delta_norm and norm_b <= min_delta_norm:
            pairs.append(PairCarry(match, float("nan"), float("nan"), False, False))
            continue
        cosine = (
            float(change_a @ change_b / (norm_a * norm_b))
            if norm_a > 0 and norm_b > 0
            else float("nan")
        )
        relative_error = (
            float((change_b - change_a).norm() / norm_a) if norm_a > 0 else float("inf")
        )
        carries = relative_error <= tolerance and norm_b > min_delta_norm
        pairs.append(PairCarry(match, cosine, relative_error, carries, True))
    return CarryEvaluation(pairs)


def measure_ablation_carry(
    model: HookedSAETransformer,
    sae_a: SAE[Any],
    sae_b: SAE[Any],
    input_ids: torch.Tensor,
    *,
    feature_indices: Sequence[int] | None = None,
    tolerance: float = DEFAULT_CARRY_TOLERANCE,
    min_delta_norm: float = DEFAULT_MIN_DELTA_NORM,
    shuffle_matches: bool = False,
    **model_kwargs: Any,
) -> CarryEvaluation:
    """Measure how often feature removals carry from one SAE to another.

    Matches the two SAEs' features by decoder-direction agreement, then removes
    each matched feature from `sae_a` and, separately, its match from `sae_b`,
    and compares the model-output changes on the same inputs. The reported
    `carry_fraction` is the share of matched pairs whose second removal
    reproduces the first.

    Two forward passes per pair are needed, plus one baseline pass per SAE, so
    restrict `feature_indices` (features of `sae_a`) to bound the cost.

    Args:
        model: Model exposing the hook named by both SAEs' metadata. Both SAEs
            must hook the same site.
        sae_a: The SAE whose features are removed and reported.
        sae_b: The SAE trained from another seed on the same site.
        input_ids: Held-out token ids the removals are measured on, shape (batch, seq_len).
        feature_indices: Restrict the measurement to these features of `sae_a`.
            Defaults to every feature of `sae_a`.
        tolerance: Maximum relative error for a removal to carry.
        min_delta_norm: Removals changing the output by at most this norm are
            no-ops; pairs where both removals are no-ops are excluded from the
            fraction.
        shuffle_matches: Randomly permute the matched partners among the
            features of `sae_b`, the paper's post hoc control. The carry
            fraction should fall to chance level.
        **model_kwargs: Forwarded to the model forward pass.

    Returns:
        A `CarryEvaluation` with one verdict per measured pair.
    """
    directions_a = sae_a.W_dec.detach()
    directions_b = sae_b.W_dec.detach()
    matches = match_feature_directions(directions_a, directions_b)
    if feature_indices is not None:
        wanted = set(feature_indices)
        matches = [match for match in matches if match.index_a in wanted]
    if not matches:
        return CarryEvaluation([])
    if shuffle_matches:
        matches = shuffled_matches(matches, directions_a, directions_b)
    indices_a = [match.index_a for match in matches]
    indices_b = [match.index_b for match in matches]
    deltas_a = ablation_output_deltas(
        model, sae_a, input_ids, indices_a, **model_kwargs
    )
    deltas_b = ablation_output_deltas(
        model, sae_b, input_ids, indices_b, **model_kwargs
    )
    return evaluate_carry(
        deltas_a,
        deltas_b,
        matches,
        tolerance=tolerance,
        min_delta_norm=min_delta_norm,
    )


def _feature_ablation_hook(
    index: int,
) -> Callable[[torch.Tensor, Any], torch.Tensor]:
    def hook(activations: torch.Tensor, hook: Any) -> torch.Tensor:  # noqa: ARG001
        activations[..., index] = 0.0
        return activations

    return hook


def _logits(output: Any) -> torch.Tensor:
    """Extract the logits tensor from a model forward pass output."""
    if isinstance(output, tuple):
        output = output[0]
    if not isinstance(output, torch.Tensor):
        raise ValueError(
            f"Expected logits from the model forward pass, got {type(output)}."
        )
    return output
