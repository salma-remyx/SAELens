"""Spectral editing of activations (SEA).

SEA is a training-free, inference-time editing method. Given last-token
activations collected for neutral, positive and negative demonstrations, it
computes the cross-covariance of the neutral activations with each labelled
set, takes the SVD of both matrices, and selects

- the top directions of the neutral/positive spectrum, which maximise the
  covariance with the positive demonstrations, and
- the bottom directions of the neutral/negative spectrum, dropping the
  directions that maximise the covariance with the negative demonstrations.

At inference time both orthogonal projections are applied to the activations
of every token position and merged, rescaling each coordinate so that its norm
over the sequence is unchanged by the edit.

Adapted from "Spectral Editing of Activations for Large Language Model
Alignment" (Qiu et al., arXiv:2405.09719). Only the linear variant is ported;
the non-linear feature-function extension and the paper's TruthfulQA / BBQ
evaluation suite are out of scope.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

# Guards the per-coordinate rescaling of the merge against division by zero
# when both projections remove a coordinate entirely.
_MERGE_EPS = 1e-8


def _cross_covariance(neutral: torch.Tensor, labelled: torch.Tensor) -> torch.Tensor:
    """Estimates the cross-covariance of paired activation sets.

    This is the empirical estimate of E[H (H_label)^T] over the paired
    demonstrations, computed on the raw activations as in Eq. 2 of the paper
    (the mean is not subtracted).

    Args:
        neutral: (num_demonstrations, d_model) neutral activations.
        labelled: (num_demonstrations, d_model) positive or negative
            activations, paired row-wise with neutral.

    Returns:
        (d_model, d_model) cross-covariance matrix.
    """
    return neutral.T @ labelled / neutral.shape[0]


def _num_kept_directions(singular_values: torch.Tensor, variance_ratio: float) -> int:
    """Finds the rank threshold of a singular value spectrum.

    Returns the smallest k such that the squared singular values of the top k
    directions explain at least variance_ratio of the total.
    """
    explained = singular_values.pow(2)
    explained = explained / explained.sum()
    cumulative = torch.cumsum(explained, dim=0)
    index = int(torch.searchsorted(cumulative, variance_ratio))
    return min(index + 1, singular_values.numel())


def _editing_projection(
    cross_cov: torch.Tensor, variance_ratio: float, keep_top: bool
) -> torch.Tensor:
    """Builds the orthogonal projection onto a left singular subspace.

    Args:
        cross_cov: (d_model, d_model) cross-covariance matrix.
        variance_ratio: Explained variance threshold used to pick the rank.
        keep_top: If True, keeps the top directions of maximal covariance. If
            False, drops them and keeps the residual subspace instead.

    Returns:
        (d_model, d_model) symmetric projection matrix.
    """
    u, s, _ = torch.linalg.svd(cross_cov, full_matrices=True)
    k = _num_kept_directions(s, variance_ratio)
    kept = u[:, :k] if keep_top else u[:, k:]
    return kept @ kept.T


class SpectralEditor:
    """Spectral editing of the activations at a single hook point.

    Fits a pair of orthogonal editing projections from paired last-token
    activations of neutral, positive and negative demonstrations, then applies
    them to the activations of every token position during inference.

    Args:
        variance_ratio: Fraction of explained variance used as the rank
            threshold of each spectrum. The top directions covering this
            fraction are kept for the positive projection and dropped for the
            negative one. The paper uses values close to one (for example
            0.998).
    """

    def __init__(self, variance_ratio: float = 0.998):
        if not 0.0 < variance_ratio < 1.0:
            raise ValueError(f"variance_ratio must be in (0, 1), got {variance_ratio}")
        self.variance_ratio = variance_ratio
        self.positive_projection: torch.Tensor | None = None
        self.negative_projection: torch.Tensor | None = None
        self.positive_rank = 0
        self.negative_rank = 0

    def fit(
        self,
        neutral: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor,
    ) -> SpectralEditor:
        """Computes the editing projections from demonstration activations.

        Args:
            neutral: (num_demonstrations, d_model) last-token activations of
                the demonstrations without a labelled completion.
            positive: (num_demonstrations, d_model) last-token activations of
                the positive demonstrations, paired row-wise with neutral.
            negative: (num_demonstrations, d_model) last-token activations of
                the negative demonstrations, paired row-wise with neutral.

        Returns:
            self, after fitting.
        """
        if (
            neutral.dim() != 2
            or neutral.shape != positive.shape
            or neutral.shape != negative.shape
        ):
            raise ValueError(
                "neutral, positive and negative activations must be paired "
                "(num_demonstrations, d_model) tensors, got "
                f"{neutral.shape}, {positive.shape} and {negative.shape}"
            )
        neutral = neutral.to(torch.float32)
        positive = positive.to(torch.float32)
        negative = negative.to(torch.float32)
        self.positive_projection = _editing_projection(
            _cross_covariance(neutral, positive),
            self.variance_ratio,
            keep_top=True,
        )
        self.negative_projection = _editing_projection(
            _cross_covariance(neutral, negative),
            self.variance_ratio,
            keep_top=False,
        )
        self.positive_rank = int(torch.round(self.positive_projection.trace()))
        self.negative_rank = int(torch.round(self.negative_projection.trace()))
        return self

    def edit(self, activations: torch.Tensor) -> torch.Tensor:
        """Applies the editing projections to the activations of a pass.

        Each token position is projected with both editing matrices and the
        results are merged, rescaling every coordinate so that its norm over
        the token dimension is unchanged by the edit (Eq. 3 and 4 of the
        paper).

        Args:
            activations: (..., sequence, d_model) activations of a forward
                pass, with the token dimension second to last.

        Returns:
            The edited activations, in float32, with the shape of the input.
        """
        if self.positive_projection is None or self.negative_projection is None:
            raise RuntimeError(
                "SpectralEditor.fit must be called before editing activations"
            )
        activations = activations.to(torch.float32)
        # Both projections are symmetric (U U^T), so no transpose is needed.
        merged = (
            activations @ self.positive_projection
            + activations @ self.negative_projection
        )
        original_norm = activations.pow(2).sum(dim=-2).sqrt()
        merged_norm = merged.pow(2).sum(dim=-2).sqrt().clamp_min(_MERGE_EPS)
        return merged * (original_norm / merged_norm).unsqueeze(-2)

    def make_hook(self) -> Callable[..., torch.Tensor]:
        """Returns a TransformerLens forward hook applying this editor.

        The returned hook matches the (activations, hook=...) call signature
        consumed by run_with_hooks and run_with_hooks_with_saes, and returns
        the edited activations in the dtype it received them in.
        """

        def spectral_editing_hook(
            activations: torch.Tensor, **kwargs: Any
        ) -> torch.Tensor:
            return self.edit(activations).to(activations.dtype)

        return spectral_editing_hook


def spectral_editing_fwd_hooks(
    editors: dict[int, SpectralEditor],
    hook_name: str = "hook_mlp_out",
) -> list[tuple[str, Callable[..., torch.Tensor]]]:
    """Builds the fwd_hooks list editing the given layers of a model.

    Args:
        editors: Mapping from layer index to the fitted editor of that layer.
        hook_name: Name of the hook point to edit within each block, as it
            appears in the activation cache. The paper edits the output of the
            MLP layers.

    Returns:
        A list of (hook point name, hook) pairs, for example for
        HookedSAETransformer.run_with_hooks_with_saes.
    """
    return [
        (f"blocks.{layer}.{hook_name}", editor.make_hook())
        for layer, editor in sorted(editors.items())
    ]
