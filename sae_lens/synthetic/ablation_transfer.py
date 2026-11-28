"""
Measuring whether feature ablations carry across differently-seeded SAEs.

Two SAEs trained on the same activations from different random seeds learn
different features. Matching them one to one by decoder direction (the usual
Hungarian assignment on cosine similarity) says which latent in one corresponds
to which latent in the other, but matched features can point alike while
responding to different inputs, so removing them need not change the
reconstruction the same way.

Reference: "Carrying Feature Ablations Across Sparse Autoencoder Seeds"
(https://arxiv.org/abs/2611.34637)

We remove a feature from one SAE and, separately, its match from the other,
then compare the two changes in the SAE output on the same held out
activations. When the second change nearly reproduces the first, the removal
carries across seeds. Two null controls come with the metric: an SAE whose
directions stay random, and post hoc shuffling of the matches among trained
features. Both should give a carry rate of zero.
"""

from dataclasses import dataclass
from typing import Any

import torch
from scipy.optimize import linear_sum_assignment

from sae_lens.saes.sae import SAE
from sae_lens.synthetic.activation_generator import ActivationGenerator
from sae_lens.synthetic.feature_dictionary import FeatureDictionary
from sae_lens.util import cosine_similarities


def match_features_by_direction(
    decoder_a: torch.Tensor,
    decoder_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Match the features of two SAEs one to one by decoder direction.

    Uses the Hungarian algorithm on absolute cosine similarity. This is the
    direction-based matching that the carry metric is meant to stress test.

    Args:
        decoder_a: Decoder directions of shape (num_features_a, d_in)
        decoder_b: Decoder directions of shape (num_features_b, d_in)

    Returns:
        A tuple of aligned index tensors (features_a, features_b), each of shape
            (num_matches,), where num_matches is the smaller feature count.
    """
    cos_sim = cosine_similarities(decoder_a.detach(), decoder_b.detach()).abs()

    # Hungarian minimizes cost, so flip the similarity.
    rows, cols = linear_sum_assignment(1 - cos_sim.cpu().numpy())

    device = decoder_a.device
    return (
        torch.as_tensor(rows, device=device),
        torch.as_tensor(cols, device=device),
    )


@torch.no_grad()
def ablation_effects(sae: SAE[Any], hidden_acts: torch.Tensor) -> torch.Tensor:
    """
    Change in an SAE's output caused by removing each feature on its own.

    For every latent, the latent is zeroed after encoding and the input is
    decoded again; the returned tensor is that reconstruction minus the
    unablated reconstruction. Because the decoder is linear this is minus the
    feature's contribution to its own reconstruction, but computing it through
    ``decode`` keeps the definition valid for any SAE architecture.

    Args:
        sae: The SAE to remove features from
        hidden_acts: Held out activations of shape (num_samples, d_in)

    Returns:
        Tensor of shape (num_features, num_samples, d_in)
    """
    latents = sae.encode(hidden_acts)
    baseline = sae.decode(latents)

    effects = []
    for feature in range(latents.shape[1]):
        ablated = latents.clone()
        ablated[:, feature] = 0.0
        effects.append(sae.decode(ablated) - baseline)

    return torch.stack(effects, dim=0)


@dataclass
class AblationCarryResult:
    """
    Per-pair measurements behind the ablation carry rate.

    All similarity matrices are indexed [feature of A, feature of B] and are
    kept in full so that post hoc controls (matching the features some other
    way, or shuffling the matches) can be evaluated without re-running the
    ablations.
    """

    matches_a: torch.Tensor
    """Indices into A's features that were matched, shape (num_matches,)"""

    matches_b: torch.Tensor
    """Indices into B's features matched to ``matches_a``, shape (num_matches,)"""

    direction_similarity: torch.Tensor
    """Absolute cosine similarity of decoder directions, shape (num_a, num_b)"""

    contribution_similarity: torch.Tensor
    """Cosine similarity of per-sample feature contributions, shape (num_a, num_b)"""

    output_similarity: torch.Tensor
    """Cosine similarity of the ablation effects, shape (num_a, num_b)"""

    magnitude_ratio: torch.Tensor
    """Ratio of effect norms ||delta_b|| / ||delta_a||, shape (num_a, num_b)"""

    effect_norm_a: torch.Tensor
    """Flattened norm of each of A's ablation effects, shape (num_a,)"""

    effect_norm_b: torch.Tensor
    """Flattened norm of each of B's ablation effects, shape (num_b,)"""

    cosine_threshold: float
    """Minimum cosine similarity between the two effects for a removal to carry"""

    magnitude_tolerance: float
    """Largest effect norm ratio, in either direction, for a removal to carry"""

    min_effect_norm: float
    """Effects below this norm are unmeasurable and skipped rather than scored"""

    @property
    def carries(self) -> torch.Tensor:
        """Whether each matched pair's removal carries, shape (num_matches,)."""
        return self._pair_carries(self.matches_b)

    @property
    def num_scored(self) -> int:
        """Number of matched pairs with a measurable effect on both sides."""
        return int(self._pair_scoreable(self.matches_b).sum().item())

    @property
    def num_negligible(self) -> int:
        """Number of matched pairs below ``min_effect_norm`` on either side."""
        return self.matches_a.numel() - self.num_scored

    @property
    def carry_rate(self) -> float:
        """Fraction of scored matched pairs whose removal carries."""
        return self.carry_rate_for_matching(self.matches_b)

    @property
    def direction_auroc(self) -> float:
        """AUROC of direction similarity at predicting which removals carry."""
        return self._screening_auroc(self.direction_similarity)

    @property
    def contribution_auroc(self) -> float:
        """AUROC of contribution similarity at predicting which removals carry."""
        return self._screening_auroc(self.contribution_similarity)

    def carry_rate_for_matching(self, matches_b: torch.Tensor) -> float:
        """
        Carry rate for an arbitrary pairing of A's features to B's features.

        Args:
            matches_b: Index into B's features, aligned with ``matches_a``

        Returns:
            Fraction of scored pairs whose removal carries, or 0.0 if no pair
                has a measurable effect on both sides.
        """
        scoreable = self._pair_scoreable(matches_b)
        num_scored = int(scoreable.sum().item())
        if num_scored == 0:
            return 0.0
        num_carries = int((self._pair_carries(matches_b) & scoreable).sum().item())
        return num_carries / num_scored

    def shuffled_control_carry_rate(
        self,
        num_permutations: int = 100,
        generator: torch.Generator | None = None,
    ) -> float:
        """
        Post hoc control: carry rate when matches are shuffled among B's features.

        A high carry rate is only meaningful if it drops under a pairing that
        ignores the features, so this averages the carry rate over random
        permutations of the match.

        Args:
            num_permutations: Number of random matchings to average over
            generator: Optional torch generator for reproducibility

        Returns:
            Mean carry rate across the shuffled matchings
        """
        num_features_b = self.output_similarity.shape[1]
        rates = [
            self.carry_rate_for_matching(
                torch.randperm(
                    num_features_b, generator=generator, device=self.matches_b.device
                )
            )
            for _ in range(num_permutations)
        ]
        return sum(rates) / num_permutations

    def to_log_dict(self, prefix: str = "") -> dict[str, float | int]:
        """Convert to a flat dictionary of scalar summaries for logging."""
        similarities = {
            "mean_direction_similarity": self.direction_similarity,
            "mean_contribution_similarity": self.contribution_similarity,
            "mean_output_similarity": self.output_similarity,
        }
        log_dict: dict[str, float | int] = {
            f"{prefix}carry_rate": self.carry_rate,
            f"{prefix}num_scored": self.num_scored,
            f"{prefix}num_negligible": self.num_negligible,
            f"{prefix}direction_auroc": self.direction_auroc,
            f"{prefix}contribution_auroc": self.contribution_auroc,
        }
        for name, matrix in similarities.items():
            matched = matrix[self.matches_a, self.matches_b]
            log_dict[f"{prefix}{name}"] = float(matched.mean().item())
        return log_dict

    def _pair_carries(self, matches_b: torch.Tensor) -> torch.Tensor:
        similarity = self.output_similarity[self.matches_a, matches_b]
        ratio = self.magnitude_ratio[self.matches_a, matches_b]
        return (
            (similarity >= self.cosine_threshold)
            & (ratio <= self.magnitude_tolerance)
            & (ratio >= 1.0 / self.magnitude_tolerance)
        )

    def _pair_scoreable(self, matches_b: torch.Tensor) -> torch.Tensor:
        return (self.effect_norm_a[self.matches_a] >= self.min_effect_norm) & (
            self.effect_norm_b[matches_b] >= self.min_effect_norm
        )

    def _screening_auroc(self, similarity: torch.Tensor) -> float:
        """AUROC of a similarity matrix restricted to the matched, scored pairs."""
        scoreable = self._pair_scoreable(self.matches_b)
        return screening_auroc(
            similarity[self.matches_a[scoreable], self.matches_b[scoreable]],
            self._pair_carries(self.matches_b)[scoreable],
        )


def screening_auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """
    AUROC of per-pair scores at predicting a binary outcome.

    Computed as the Mann-Whitney probability that a positive pair scores higher
    than a negative pair, with ties counted as half.

    Args:
        scores: Scores of shape (num_pairs,)
        labels: Boolean outcomes of shape (num_pairs,)

    Returns:
        AUROC in [0, 1], or NaN when either class is empty
    """
    positives = scores[labels]
    negatives = scores[~labels]
    if positives.numel() == 0 or negatives.numel() == 0:
        return float("nan")

    wins = (positives.unsqueeze(1) > negatives.unsqueeze(0)).sum()
    ties = (positives.unsqueeze(1) == negatives.unsqueeze(0)).sum()
    return float((wins + 0.5 * ties).item() / (positives.numel() * negatives.numel()))


@torch.no_grad()
def measure_ablation_carry(
    sae_a: SAE[Any],
    sae_b: SAE[Any],
    hidden_acts: torch.Tensor,
    cosine_threshold: float = 0.9,
    magnitude_tolerance: float = 1.5,
    min_effect_norm: float = 1e-6,
) -> AblationCarryResult:
    """
    Measure how often feature ablations carry from one SAE to another.

    Features are matched one to one by decoder direction, each feature is
    removed on its own, and the resulting change in the SAE output is compared
    across both SAEs on the same held out activations. A removal carries when
    the second SAE's change is at least ``cosine_threshold`` aligned with the
    first and within a factor of ``magnitude_tolerance`` of it in norm.

    Args:
        sae_a: First SAE
        sae_b: Second SAE, trained on the same activations from another seed
        hidden_acts: Held out activations of shape (num_samples, d_in), shared
            by both SAEs
        cosine_threshold: Minimum cosine similarity between the two effects
        magnitude_tolerance: Maximum ratio between the two effect norms
        min_effect_norm: Effects below this norm are skipped rather than scored

    Returns:
        AblationCarryResult holding the per-pair measurements and the carry rate
    """
    sae_a.eval()
    sae_b.eval()

    effects_a = ablation_effects(sae_a, hidden_acts)
    effects_b = ablation_effects(sae_b, hidden_acts)

    # The layer-level screening signal: how much each feature contributes to
    # its own SAE's reconstruction on each held out sample.
    contributions_a = effects_a.norm(dim=-1)
    contributions_b = effects_b.norm(dim=-1)

    effect_norm_a = effects_a.flatten(1).norm(dim=1)
    effect_norm_b = effects_b.flatten(1).norm(dim=1)

    matches_a, matches_b = match_features_by_direction(sae_a.W_dec, sae_b.W_dec)

    directions_a = sae_a.W_dec.detach()
    directions_b = sae_b.W_dec.detach()

    return AblationCarryResult(
        matches_a=matches_a,
        matches_b=matches_b,
        direction_similarity=cosine_similarities(directions_a, directions_b).abs(),
        contribution_similarity=cosine_similarities(contributions_a, contributions_b),
        output_similarity=cosine_similarities(
            effects_a.flatten(1), effects_b.flatten(1)
        ),
        magnitude_ratio=effect_norm_b.unsqueeze(0)
        / effect_norm_a.unsqueeze(1).clamp(min=min_effect_norm),
        effect_norm_a=effect_norm_a,
        effect_norm_b=effect_norm_b,
        cosine_threshold=cosine_threshold,
        magnitude_tolerance=magnitude_tolerance,
        min_effect_norm=min_effect_norm,
    )


@torch.no_grad()
def eval_ablation_carry_on_synthetic_data(
    sae_a: SAE[Any],
    sae_b: SAE[Any],
    feature_dict: FeatureDictionary,
    activations_generator: ActivationGenerator,
    num_samples: int = 10_000,
    batch_size: int | None = None,
    cosine_threshold: float = 0.9,
    magnitude_tolerance: float = 1.5,
    min_effect_norm: float = 1e-6,
) -> AblationCarryResult:
    """
    Measure ablation carry between two SAEs on freshly sampled synthetic data.

    Both SAEs are evaluated on the same held out activations, which the feature
    dictionary generates from a fresh batch of feature activations.

    Args:
        sae_a: First SAE
        sae_b: Second SAE, trained on the same activations from another seed
        feature_dict: Feature dictionary that maps feature activations to the
            hidden activations the SAEs were trained on
        activations_generator: Generator that produces feature activations
        num_samples: Number of held out samples to evaluate on
        batch_size: Batch size for generating samples. If None, generates all
            samples at once.
        cosine_threshold: Minimum cosine similarity between the two effects
        magnitude_tolerance: Maximum ratio between the two effect norms
        min_effect_norm: Effects below this norm are skipped rather than scored

    Returns:
        AblationCarryResult holding the per-pair measurements and the carry rate
    """
    if batch_size is None:
        batch_size = num_samples

    hidden_acts: list[torch.Tensor] = []
    num_processed = 0
    while num_processed < num_samples:
        current_batch_size = min(batch_size, num_samples - num_processed)
        feature_acts = activations_generator.sample(current_batch_size)
        hidden_acts.append(feature_dict(feature_acts))
        num_processed += current_batch_size

    return measure_ablation_carry(
        sae_a,
        sae_b,
        torch.cat(hidden_acts),
        cosine_threshold=cosine_threshold,
        magnitude_tolerance=magnitude_tolerance,
        min_effect_norm=min_effect_norm,
    )
