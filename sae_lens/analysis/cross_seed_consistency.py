"""
Cross-seed consistency metrics for sparse autoencoders.

SAEs trained with different random seeds can learn different dictionaries for
the same data, which limits the reliability of SAE-based analyses. This module
implements the consistency-measurement protocol of "Beyond SAEs: Consistent
Concept Discovery with Sparse Coding" (https://arxiv.org/abs/2610.23801):
dictionaries from two runs are aligned with a Hungarian assignment on decoder
atoms, then consistency is reported for the dictionaries (mean absolute cosine
similarity of matched atoms) and for the coefficients (mean per-latent cosine
similarity of the two encodings of the same activations, after alignment).

Any pair of SAEs exposing the standard W_dec / encode contract can be compared,
including SAEs with different architectures or different numbers of latents.
"""

from dataclasses import dataclass
from typing import Any

import torch
from scipy.optimize import linear_sum_assignment

from sae_lens.saes.sae import SAE
from sae_lens.util import cosine_similarities


@dataclass
class DictionaryMatch:
    """Hungarian alignment between the decoder atoms of two SAEs."""

    a_indices: torch.Tensor
    """Atom indices in the first dictionary, shape (num_matches,)"""

    b_indices: torch.Tensor
    """Matching atom indices in the second dictionary, shape (num_matches,)"""

    similarities: torch.Tensor
    """Absolute cosine similarity of each matched pair, shape (num_matches,)"""

    @property
    def mean_similarity(self) -> float:
        """Mean absolute cosine similarity across matched pairs."""
        return self.similarities.mean().item()


@dataclass
class CrossSeedConsistencyResult:
    """Consistency between two SAE training runs on shared activations."""

    dictionary_consistency: float
    """Mean absolute cosine similarity of Hungarian-matched decoder atom pairs"""

    coefficient_consistency: float
    """Mean per-latent cosine similarity of matched coefficients"""

    match: DictionaryMatch
    """The atom alignment both consistency scores are computed under"""

    def to_log_dict(self, prefix: str = "") -> dict[str, float | int]:
        """Convert to a flat dictionary for logging (e.g. to wandb)."""
        return {
            f"{prefix}dictionary_consistency": self.dictionary_consistency,
            f"{prefix}coefficient_consistency": self.coefficient_consistency,
            f"{prefix}num_matched_atoms": int(self.match.similarities.shape[0]),
        }


def match_dictionaries(
    W_dec_a: torch.Tensor, W_dec_b: torch.Tensor
) -> DictionaryMatch:
    """
    Align two decoder dictionaries with a Hungarian assignment.

    Atoms are compared by absolute cosine similarity, so an atom and its
    negation count as the same direction.

    Args:
        W_dec_a: Decoder atoms of the first SAE, shape (d_sae_a, d_in).
        W_dec_b: Decoder atoms of the second SAE, shape (d_sae_b, d_in).

    Returns:
        A DictionaryMatch where a_indices[i] and b_indices[i] are matched atom
        indices and similarities[i] is their absolute cosine similarity. When
        the dictionaries have different sizes, only min(d_sae_a, d_sae_b)
        atoms are matched.
    """
    cos_sim = cosine_similarities(W_dec_a, W_dec_b).abs()
    # Convert to a cost matrix for the Hungarian algorithm (which minimizes).
    row_ind, col_ind = linear_sum_assignment(1 - cos_sim.detach().cpu().numpy())
    a_indices = torch.as_tensor(row_ind, device=cos_sim.device)
    b_indices = torch.as_tensor(col_ind, device=cos_sim.device)
    return DictionaryMatch(
        a_indices=a_indices,
        b_indices=b_indices,
        similarities=cos_sim[a_indices, b_indices],
    )


def dictionary_consistency(sae_a: SAE[Any], sae_b: SAE[Any]) -> float:
    """
    Measure dictionary consistency between two SAEs.

    Computes the mean absolute cosine similarity of Hungarian-matched decoder
    atom pairs. A score of 1.0 means every atom in one run has an identical
    counterpart in the other; a score near 0 means the runs learned unrelated
    dictionaries.

    Args:
        sae_a: First SAE.
        sae_b: Second SAE, e.g. trained with a different seed.

    Returns:
        Dictionary consistency in [0, 1].
    """
    return match_dictionaries(sae_a.W_dec, sae_b.W_dec).mean_similarity


@torch.no_grad()
def coefficient_consistency(
    sae_a: SAE[Any],
    sae_b: SAE[Any],
    activations: torch.Tensor,
    batch_size: int | None = None,
    match: DictionaryMatch | None = None,
) -> float:
    """
    Measure coefficient consistency between two SAEs on shared activations.

    The same activations are encoded by both SAEs, the latents of the second
    SAE are aligned to the first via the dictionary match (computed from the
    decoder weights when not provided), and the cosine similarity of each
    matched latent's coefficient vectors is averaged over latents. A latent
    that never fires in either run contributes 0, as does a latent that fires
    in only one run.

    Args:
        sae_a: First SAE.
        sae_b: Second SAE, e.g. trained with a different seed.
        activations: Shared activations to encode, shape (num_samples, d_in).
        batch_size: Number of samples encoded per batch. If None, all samples
            are encoded at once.
        match: Optional precomputed dictionary alignment.

    Returns:
        Coefficient consistency, in [0, 1] for non-negative activations.
    """
    sae_a.eval()
    sae_b.eval()

    if match is None:
        match = match_dictionaries(sae_a.W_dec, sae_b.W_dec)

    if batch_size is None:
        batch_size = activations.shape[0]

    a_indices = match.a_indices.to(activations.device)
    b_indices = match.b_indices.to(activations.device)

    # Accumulate per-latent dot products and squared norms over batches so the
    # per-latent cosine similarity is computed over all samples at once.
    dots = torch.zeros(
        a_indices.shape[0], dtype=torch.float64, device=activations.device
    )
    sq_norms_a = torch.zeros_like(dots)
    sq_norms_b = torch.zeros_like(dots)

    for start in range(0, activations.shape[0], batch_size):
        chunk = activations[start : start + batch_size]
        acts_a = sae_a.encode(chunk)[:, a_indices].double()
        acts_b = sae_b.encode(chunk)[:, b_indices].double()
        dots += (acts_a * acts_b).sum(dim=0)
        sq_norms_a += acts_a.pow(2).sum(dim=0)
        sq_norms_b += acts_b.pow(2).sum(dim=0)

    # Clamp to match the divide-by-zero guard in cosine_similarities: latents
    # that never fire in either run score 0 rather than NaN.
    denom = (sq_norms_a.sqrt() * sq_norms_b.sqrt()).clamp(min=1e-8)
    return (dots / denom).mean().item()


@torch.no_grad()
def cross_seed_consistency(
    sae_a: SAE[Any],
    sae_b: SAE[Any],
    activations: torch.Tensor,
    batch_size: int | None = None,
) -> CrossSeedConsistencyResult:
    """
    Compare two SAE training runs with the full consistency protocol.

    Convenience wrapper computing both dictionary consistency (decoder weights
    only) and coefficient consistency (on shared activations), re-using a
    single dictionary alignment for both scores.

    Args:
        sae_a: First SAE.
        sae_b: Second SAE, e.g. trained with a different seed.
        activations: Shared activations to encode, shape (num_samples, d_in).
        batch_size: Number of samples encoded per batch. If None, all samples
            are encoded at once.

    Returns:
        A CrossSeedConsistencyResult with both scores and the alignment.
    """
    match = match_dictionaries(sae_a.W_dec, sae_b.W_dec)
    return CrossSeedConsistencyResult(
        dictionary_consistency=match.mean_similarity,
        coefficient_consistency=coefficient_consistency(
            sae_a, sae_b, activations, batch_size=batch_size, match=match
        ),
        match=match,
    )
