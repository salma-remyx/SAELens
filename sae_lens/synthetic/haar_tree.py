"""Organise a flat top-k SAE dictionary into a semantically local binary tree.

Adapted from "HaarSAE: A Concept Is a Neighbourhood, Not an Atom"
(https://arxiv.org/abs/2612.07792v1).

HaarSAE identifies the d_sae dictionary atoms of a flat top-k SAE with the
leaves of a fixed binary tree and adds a single Haar-wavelet proximity loss
between the post-activation profiles of sibling atoms. The weight of that loss
is reverse-annealed: strong early in training and exactly zero at the end, so
the final objective is plain reconstruction and any surviving tree structure is
a property of the learned dictionary rather than a test-time constraint.

This module provides both halves of that experiment on top of the synthetic
pipeline in this package:

- `haar_proximity_loss`, `haar_loss_weight` and `HaarTopKTrainingSAE`: the
  training-time regulariser. `HaarTopKTrainingSAE` only overrides
  `calculate_aux_loss`, so the forward pass, decoder, sparsity rule and
  inference path are unchanged from `TopKTrainingSAE`.
- `tree_distances`, `ground_truth_sibling_pairs` and `tree_locality_metrics`:
  measurement of whether a trained dictionary actually recovered tree locality,
  against the ground-truth feature hierarchy that generated the activations.

The Haar proximity between two sibling atoms is the squared norm of their Haar
detail coefficient, computed on activation profiles that are L2-normalised over
the batch. It is therefore exactly `1 - cosine_similarity` between the sibling
profiles: zero when siblings co-fire on the same samples, one when they never
do. Normalising keeps the term scale-free, so it measures the shape of the
neighbourhood rather than the magnitude of the activations.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from itertools import combinations
from typing import Any

import torch
from scipy.optimize import linear_sum_assignment
from typing_extensions import override

from sae_lens.registry import register_sae_training_class
from sae_lens.saes.sae import SAEConfig, TrainStepInput
from sae_lens.saes.topk_sae import (
    TopKSAEConfig,
    TopKTrainingSAE,
    TopKTrainingSAEConfig,
)
from sae_lens.synthetic.hierarchy import Hierarchy
from sae_lens.util import cosine_similarities


def sibling_pair_indices(
    d_sae: int, device: torch.device | str | None = None
) -> torch.Tensor:
    """
    Latent index pairs that are siblings in the canonical binary tree.

    Atoms are assigned to leaves in index order, so the canonical tree pairs
    (0, 1), (2, 3), ... A trailing atom is left unpaired when d_sae is odd.

    Args:
        d_sae: Number of SAE latents (leaves of the tree)
        device: Device to place the index tensor on

    Returns:
        Long tensor of shape (num_pairs, 2)
    """
    if d_sae < 2:
        return torch.empty(0, 2, dtype=torch.long, device=device)
    return torch.stack(
        (
            torch.arange(0, d_sae - 1, 2, device=device),
            torch.arange(1, d_sae, 2, device=device),
        ),
        dim=1,
    )


def haar_proximity_loss(
    feature_acts: torch.Tensor,
    sibling_pairs: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Haar-wavelet proximity loss between the activation profiles of sibling atoms.

    Each sibling pair contributes the squared norm of its Haar detail
    coefficient, ``||(p_i - p_j)||^2 / 2`` where ``p_i`` and ``p_j`` are the
    post-activation profiles L2-normalised over the batch. For live atoms this
    equals ``1 - cosine_similarity(p_i, p_j)``, so the loss is zero when all
    sibling pairs co-fire and one when their profiles are orthogonal.

    Pairs where either atom never fires in the batch are excluded, so a dead
    atom does not drag its sibling towards zero.

    Args:
        feature_acts: Post-activation values of shape (batch_size, d_sae)
        sibling_pairs: Long tensor of shape (num_pairs, 2) naming the siblings.
            Defaults to the pairs of the canonical binary tree.

    Returns:
        Scalar loss tensor
    """
    if sibling_pairs is None:
        sibling_pairs = sibling_pair_indices(
            feature_acts.shape[-1], device=feature_acts.device
        )
    if sibling_pairs.shape[0] == 0:
        return feature_acts.sum() * 0.0

    left = feature_acts[..., sibling_pairs[:, 0]]
    right = feature_acts[..., sibling_pairs[:, 1]]
    left_norms = left.norm(dim=0)
    right_norms = right.norm(dim=0)
    alive = (left_norms > 0) & (right_norms > 0)
    if not alive.any():
        return feature_acts.sum() * 0.0

    # clamp only guards the divisions for pairs that `alive` already excludes
    tiny = torch.finfo(left.dtype).tiny
    left_profiles = left / left_norms.clamp(min=tiny)
    right_profiles = right / right_norms.clamp(min=tiny)
    detail_sq = (left_profiles - right_profiles).pow(2).sum(dim=0) / 2.0
    return detail_sq[alive].mean()


def haar_loss_weight(
    step: int,
    coefficient: float,
    anneal_steps: int | None,
) -> float:
    """
    Reverse-annealed weight of the Haar proximity loss.

    The weight decays linearly from `coefficient` at step 0 to exactly zero at
    `anneal_steps`, and stays zero afterwards. Passing `anneal_steps=None` (or a
    non-positive value) keeps the weight constant at `coefficient` instead.

    Args:
        step: Current training step
        coefficient: Weight at step 0
        anneal_steps: Step at which the weight reaches zero

    Returns:
        The loss weight to apply at `step`
    """
    if anneal_steps is None or anneal_steps <= 0:
        return coefficient
    return coefficient * max(0.0, 1.0 - step / anneal_steps)


@dataclass
class HaarTopKTrainingSAEConfig(TopKTrainingSAEConfig):
    """
    Configuration for training a HaarTopKTrainingSAE.

    Args:
        haar_loss_coefficient (float): Weight of the Haar proximity loss at
            step 0. The forward pass, decoder and top-k sparsity rule are
            unchanged; only the auxiliary loss differs from TopKTrainingSAE.
        haar_anneal_steps (int | None): Step at which the Haar proximity loss
            weight reaches exactly zero, so the end of training optimises plain
            reconstruction. Set to None to keep the weight constant.

        All other arguments are inherited from TopKTrainingSAEConfig.
    """

    haar_loss_coefficient: float = 1.0
    haar_anneal_steps: int | None = None

    @override
    @classmethod
    def architecture(cls) -> str:
        return "haar_topk"

    @override
    def get_inference_config_class(self) -> type[SAEConfig]:
        # the Haar regulariser only shapes training; the trained SAE is a
        # plain TopK SAE at inference time
        return TopKSAEConfig


class HaarTopKTrainingSAE(TopKTrainingSAE):
    """
    TopK SAE whose sibling atoms are trained to share activation profiles.

    Only `calculate_aux_loss` differs from `TopKTrainingSAE`: a Haar proximity
    term between the post-top-k activation profiles of sibling atoms is added
    alongside the usual dead-neuron auxiliary reconstruction loss, weighted by a
    reverse-annealed schedule that reaches exactly zero once
    `haar_anneal_steps` training steps have elapsed.

    Use `train_toy_sae` with an instance of this class to run the synthetic
    experiment, then score the result with `tree_locality_metrics`.
    """

    cfg: HaarTopKTrainingSAEConfig  # type: ignore[assignment]

    @override
    def calculate_aux_loss(
        self,
        step_input: TrainStepInput,
        feature_acts: torch.Tensor,
        hidden_pre: torch.Tensor,
        sae_out: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        losses = super().calculate_aux_loss(
            step_input=step_input,
            feature_acts=feature_acts,
            hidden_pre=hidden_pre,
            sae_out=sae_out,
        )
        weight = haar_loss_weight(
            step=step_input.n_training_steps,
            coefficient=self.cfg.haar_loss_coefficient,
            anneal_steps=self.cfg.haar_anneal_steps,
        )
        if weight == 0.0:
            # the objective is now plain reconstruction plus the topk aux loss
            losses["haar_proximity_loss"] = feature_acts.new_zeros(())
            return losses

        sibling_pairs = sibling_pair_indices(self.cfg.d_sae, device=feature_acts.device)
        losses["haar_proximity_loss"] = weight * haar_proximity_loss(
            feature_acts, sibling_pairs
        )
        return losses


register_sae_training_class("haar_topk", HaarTopKTrainingSAE, HaarTopKTrainingSAEConfig)


def tree_distances(d_sae: int) -> torch.Tensor:
    """
    Pairwise leaf distances in the canonical balanced binary tree.

    The distance between leaves i and j is twice the number of edges from a
    leaf up to their lowest common ancestor, which for index-ordered leaves is
    ``2 * bit_length(|i - j|)``.

    Args:
        d_sae: Number of leaves

    Returns:
        Long tensor of shape (d_sae, d_sae); siblings are at distance 2
    """
    gaps = (torch.arange(d_sae).unsqueeze(1) - torch.arange(d_sae).unsqueeze(0)).abs()
    # ceil(log2(gap + 1)) == gap.bit_length() for gap >= 0
    levels = torch.ceil(torch.log2(gaps.double() + 1)).long()
    return 2 * levels


def random_baseline_distance(d_sae: int) -> float:
    """
    Expected sibling tree distance if features were matched to random latents.

    Under a uniformly random one-to-one matching, a ground-truth sibling pair
    lands on a uniformly random pair of distinct leaves, so the expectation
    only depends on the tree.

    Args:
        d_sae: Number of SAE latents (leaves of the tree)

    Returns:
        Expected mean sibling distance, in tree edges
    """
    gaps = torch.arange(1, d_sae, dtype=torch.float64)
    pair_counts = torch.arange(d_sae - 1, 0, -1, dtype=torch.float64)
    levels = torch.ceil(torch.log2(gaps + 1))
    # each unordered pair at gap g contributes 2 * level(g) edges, and there
    # are d_sae * (d_sae - 1) ordered pairs of distinct leaves
    return (4.0 * (pair_counts * levels).sum() / (d_sae * (d_sae - 1))).item()


def ground_truth_sibling_pairs(hierarchy: Hierarchy) -> list[tuple[int, int]]:
    """
    Feature index pairs that share a parent in a ground-truth hierarchy.

    Args:
        hierarchy: The hierarchy used to generate synthetic activations

    Returns:
        List of (feature_a, feature_b) pairs, ordered as they appear in the tree
    """
    pairs: list[tuple[int, int]] = []
    stack = list(hierarchy.roots)
    while stack:
        node = stack.pop()
        feature_children = [
            child.feature_index
            for child in node.children
            if child.feature_index is not None
        ]
        pairs.extend(combinations(feature_children, 2))
        stack.extend(node.children)
    return pairs


def match_features_to_latents(
    sae_decoder: torch.Tensor,
    gt_features: torch.Tensor,
) -> torch.Tensor:
    """
    One-to-one assignment of ground-truth features to SAE latents.

    Uses the Hungarian algorithm on decoder cosine similarity, mirroring
    `mean_correlation_coefficient`.

    Args:
        sae_decoder: Decoder directions of shape (d_sae, hidden_dim)
        gt_features: Ground-truth feature vectors of shape (num_features, hidden_dim)

    Returns:
        Long tensor of shape (num_features,) mapping each feature to its latent,
        or -1 for features left unmatched when there are more features than latents
    """
    cos_sim = cosine_similarities(
        gt_features.detach().cpu(), sae_decoder.detach().cpu()
    ).abs()
    row_ind, col_ind = linear_sum_assignment(1 - cos_sim.numpy())
    assignment = torch.full((gt_features.shape[0],), -1, dtype=torch.long)
    assignment[torch.from_numpy(row_ind)] = torch.from_numpy(col_ind)
    return assignment


@dataclass
class TreeLocalityMetrics:
    """Tree-locality recovery metrics for a trained SAE dictionary."""

    mean_sibling_distance: float
    """Mean tree distance between the latents matched to ground-truth siblings"""

    sibling_adjacent_fraction: float
    """Fraction of ground-truth sibling pairs matched to sibling latents"""

    locality_score: float
    """1.0 when every sibling pair lands on sibling latents, 0.0 at chance"""

    num_sibling_pairs: int
    """Number of ground-truth sibling pairs that were matched"""

    def to_log_dict(self, prefix: str = "") -> dict[str, float | int]:
        """Convert to a flat dictionary for logging (e.g. to wandb)."""
        return {
            f"{prefix}{field.name}": getattr(self, field.name)
            for field in fields(self)
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def tree_locality_metrics(
    sae_decoder: torch.Tensor,
    gt_features: torch.Tensor,
    sibling_pairs: Sequence[tuple[int, int]],
) -> TreeLocalityMetrics:
    """
    Measure whether a trained dictionary recovered the ground-truth tree locality.

    Ground-truth features are matched one-to-one to SAE latents by decoder
    cosine similarity, then the tree distance between the latents assigned to
    each ground-truth sibling pair is compared against the distance expected
    under a random matching.

    Args:
        sae_decoder: Decoder directions of shape (d_sae, hidden_dim)
        gt_features: Ground-truth feature vectors of shape (num_features, hidden_dim)
        sibling_pairs: Ground-truth sibling pairs, e.g. from
            `ground_truth_sibling_pairs`

    Returns:
        TreeLocalityMetrics with the recovery scores

    Raises:
        ValueError: If no sibling pair could be matched to a pair of latents
    """
    assignment = match_features_to_latents(sae_decoder, gt_features)
    distances = tree_distances(sae_decoder.shape[0])
    matched = [
        (int(assignment[a]), int(assignment[b]))
        for a, b in sibling_pairs
        if assignment[a] >= 0 and assignment[b] >= 0
    ]
    if not matched:
        raise ValueError(
            "no ground-truth sibling pair was matched to a pair of latents"
        )

    pair_distances = torch.tensor(
        [int(distances[i, j]) for i, j in matched], dtype=torch.float64
    )
    mean_distance = pair_distances.mean().item()
    baseline = random_baseline_distance(sae_decoder.shape[0])
    # two distinct leaves cannot be closer than one sibling hop
    best_distance = 2.0

    return TreeLocalityMetrics(
        mean_sibling_distance=mean_distance,
        sibling_adjacent_fraction=(pair_distances == 2).double().mean().item(),
        locality_score=(baseline - mean_distance) / (baseline - best_distance),
        num_sibling_pairs=len(matched),
    )
