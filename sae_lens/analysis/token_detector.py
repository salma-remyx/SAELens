"""Executable annotations of SAE features as monotone token detectors.

A feature annotation here is a monotone linear threshold function (LTF) over
(offset, token) literals: the detector fires at a position once the weighted
count of (offset, token) matches in its surrounding context reaches a
threshold, with every weight non-negative. This follows "Executable
annotations of SAE features" (arXiv:2612.29416), which annotates each SAE
feature by learning such a function from a token stream plus the feature's
firing pattern, then evaluates the annotation directly as a per-token
detector on held-out text and scores it by F1 at the feature's natural
prevalence, with no LLM in the pipeline.

Inputs are token streams of shape (num_sequences, seq_len), as produced by
an ActivationsStore, and a firing pattern of the same shape, e.g.
`feature_acts[..., feature_index] > 0` from `SAE.encode`. CPU torch tensors
and nested lists are accepted anywhere a numpy array is.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

TokensLike = NDArray[np.integer] | Sequence[Sequence[int]]
FiringLike = NDArray[np.bool_] | Sequence[Sequence[bool]]


@dataclass(frozen=True)
class TokenLiteral:
    """One (offset, token) literal of a monotone detector.

    The literal matches at a position when `token_id` occurs `offset` tokens
    away, with offset 0 being the scored position itself.
    """

    offset: int
    token_id: int
    weight: float


@dataclass(frozen=True)
class DetectorScores:
    """Detection quality of a detector on a token stream, at natural prevalence."""

    f1: float
    precision: float
    recall: float
    prevalence: float


def _best_cuts(
    scores: NDArray[np.float64],
    labels: NDArray[np.bool_],
    total_positive: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """For each column of `scores`, maximise F1 of `scores >= threshold` over cuts.

    Ties are handled by only cutting between distinct score values, so every
    threshold considered corresponds to the prediction set it will produce at
    inference time.
    """
    n_positions, n_columns = scores.shape
    order = np.argsort(scores, axis=0, kind="stable")
    sorted_scores = np.take_along_axis(scores, order, axis=0)
    sorted_labels = labels[order]
    # Suffix counts of true positives: row k counts label hits at rows >= k,
    # i.e. among positions with score >= sorted_scores[k, column].
    true_positives = np.cumsum(sorted_labels[::-1], axis=0)[::-1].astype(np.float64)
    rows = np.arange(n_positions).reshape(-1, 1)
    false_positives = (n_positions - rows) - true_positives
    false_negatives = total_positive - true_positives
    precision = true_positives / (n_positions - rows)
    recall = true_positives / total_positive
    denominator = 2 * true_positives + false_positives + false_negatives
    f1 = np.where(denominator > 0, 2 * true_positives / denominator, 0.0)
    # A cut is only valid at the first row of each run of equal scores.
    first_occurrence = np.ones((n_positions, n_columns), dtype=bool)
    first_occurrence[1:] = sorted_scores[1:] != sorted_scores[:-1]
    f1 = np.where(first_occurrence, f1, -1.0)
    best_rows = np.argmax(f1, axis=0)
    columns = np.arange(n_columns)
    best_f1 = f1[best_rows, columns]
    best_thresholds = sorted_scores[best_rows, columns]
    return best_f1, best_thresholds


class MonotoneTokenDetector:
    """Executable per-token detector for a single SAE feature.

    The detector is a monotone linear threshold function over (offset, token)
    literals: it fires at a position when the weighted count of literals
    matched in the surrounding context reaches `threshold`. Literals and the
    threshold are learned greedily to maximise F1 at the feature's natural
    prevalence on the fitting stream. To measure annotation quality the way
    the paper does, fit on one stream and score on a held-out stream.
    """

    def __init__(
        self,
        context_radius: int = 4,
        max_literals: int = 8,
        min_precision: float = 0.5,
        min_support: int = 5,
    ) -> None:
        if context_radius < 0:
            raise ValueError(f"context_radius must be >= 0, got {context_radius}")
        if max_literals < 1:
            raise ValueError(f"max_literals must be >= 1, got {max_literals}")
        if not 0 < min_precision <= 1:
            raise ValueError(f"min_precision must be in (0, 1], got {min_precision}")
        if min_support < 1:
            raise ValueError(f"min_support must be >= 1, got {min_support}")
        self.context_radius = context_radius
        self.max_literals = max_literals
        self.min_precision = min_precision
        self.min_support = min_support
        self.literals: list[TokenLiteral] = []
        self.threshold: float = float("inf")

    def _as_stream(self, tokens: TokensLike, name: str) -> NDArray[np.integer]:
        stream = np.asarray(tokens)
        if stream.ndim != 2:
            raise ValueError(
                f"{name} must have shape (num_sequences, seq_len), got {stream.shape}"
            )
        if stream.shape[1] <= 2 * self.context_radius:
            raise ValueError(
                f"{name} sequences of length {stream.shape[1]} are too short for "
                f"context_radius {self.context_radius}"
            )
        return stream

    def fit(self, tokens: TokensLike, firing: FiringLike) -> "MonotoneTokenDetector":
        """Learn literals and threshold from a token stream and firing pattern.

        `tokens` has shape (num_sequences, seq_len) and `firing` the same shape,
        holding whether the feature fires at each position. Positions within
        `context_radius` of a sequence edge are ignored so every scored
        position has full context. Candidate literals are pruned to those
        matching at least `min_support` positions with precision at least
        `min_precision` against the feature, weighted by their precision, and
        up to `max_literals` of them are added greedily, each addition chosen
        jointly with the threshold maximising F1 on the fitting stream.
        """
        tokens_arr = self._as_stream(tokens, "tokens")
        firing_arr = np.asarray(firing).astype(bool)
        if firing_arr.shape != tokens_arr.shape:
            raise ValueError(
                f"firing must have the same shape as tokens, got {firing_arr.shape} "
                f"and {tokens_arr.shape}"
            )
        self.literals = []
        self.threshold = float("inf")
        radius = self.context_radius
        seq_len = tokens_arr.shape[1]
        labels = firing_arr[:, radius : seq_len - radius].ravel()
        total_positive = int(labels.sum())
        if total_positive == 0:
            return self
        candidates: list[TokenLiteral] = []
        presence: list[NDArray[np.bool_]] = []
        for offset in range(-radius, radius + 1):
            column = tokens_arr[:, radius + offset : seq_len - radius + offset].ravel()
            values, inverse, counts = np.unique(
                column, return_inverse=True, return_counts=True
            )
            hits = np.bincount(
                inverse, weights=labels.astype(np.float64), minlength=len(values)
            )
            precisions = hits / counts
            keep = (counts >= self.min_support) & (precisions >= self.min_precision)
            for value, precision in zip(values[keep], precisions[keep]):
                candidates.append(TokenLiteral(offset, int(value), float(precision)))
                presence.append(column == value)
        if not candidates:
            return self
        matches = np.stack(presence, axis=1)
        weights = np.array([literal.weight for literal in candidates])
        available = np.ones(len(candidates), dtype=bool)
        scores = np.zeros(labels.shape[0], dtype=np.float64)
        best_f1 = 0.0
        for _ in range(self.max_literals):
            trial = scores[:, None] + weights[None, :] * matches
            column_f1, column_thresholds = _best_cuts(trial, labels, total_positive)
            column_f1 = np.where(available, column_f1, -1.0)
            chosen = int(np.argmax(column_f1))
            if column_f1[chosen] <= best_f1 + 1e-12:
                break
            best_f1 = float(column_f1[chosen])
            self.threshold = float(column_thresholds[chosen])
            literal = candidates[chosen]
            self.literals.append(literal)
            # Accumulate in selection order so inference recomputes these
            # scores bit-for-bit and the recorded threshold stays exact.
            scores = scores + literal.weight * matches[:, chosen]
            available[chosen] = False
        return self

    def predict(self, tokens: TokensLike) -> NDArray[np.bool_]:
        """Return where the detector fires.

        The result has shape (num_sequences, seq_len - 2 * context_radius),
        aligned with the positions the detector was fitted on.
        """
        tokens_arr = self._as_stream(tokens, "tokens")
        radius = self.context_radius
        seq_len = tokens_arr.shape[1]
        num_positions = seq_len - 2 * radius
        scores = np.zeros((tokens_arr.shape[0], num_positions), dtype=np.float64)
        for literal in self.literals:
            context = tokens_arr[
                :, radius + literal.offset : seq_len - radius + literal.offset
            ]
            scores = scores + literal.weight * (context == literal.token_id)
        return scores >= self.threshold

    def score(self, tokens: TokensLike, firing: FiringLike) -> DetectorScores:
        """Score the annotation as a per-token detector on a token stream.

        F1 is computed on the stream as given, with no class rebalancing, so
        it measures detection quality at the prevalence the feature actually
        fires with — the regime in which balanced-accuracy-evaluated LLM
        descriptions are known to collapse.
        """
        tokens_arr = self._as_stream(tokens, "tokens")
        firing_arr = np.asarray(firing).astype(bool)
        if firing_arr.shape != tokens_arr.shape:
            raise ValueError(
                f"firing must have the same shape as tokens, got {firing_arr.shape} "
                f"and {tokens_arr.shape}"
            )
        predicted = self.predict(tokens)
        radius = self.context_radius
        labels = firing_arr[:, radius : firing_arr.shape[1] - radius]
        true_positives = float((predicted & labels).sum())
        false_positives = float((predicted & ~labels).sum())
        false_negatives = float((~predicted & labels).sum())
        precision = (
            true_positives / (true_positives + false_positives)
            if true_positives + false_positives > 0
            else 0.0
        )
        recall = (
            true_positives / (true_positives + false_negatives)
            if true_positives + false_negatives > 0
            else 0.0
        )
        denominator = 2 * true_positives + false_positives + false_negatives
        f1 = 2 * true_positives / denominator if denominator > 0 else 0.0
        return DetectorScores(
            f1=f1,
            precision=precision,
            recall=recall,
            prevalence=float(labels.mean()),
        )

    def describe(self, decode: Callable[[int], str], max_literals: int = 8) -> str:
        """Render the annotation as a human-readable rule.

        `decode` maps a token id to its string form, for instance
        `model.tokenizer.decode` composed with a single-element list.
        """
        if not self.literals:
            return "never fires: no (offset, token) literal passed the filters"
        lines = [f"fires when the context reaches total weight {self.threshold:.3f}:"]
        strongest = sorted(self.literals, key=lambda literal: -literal.weight)
        for literal in strongest[:max_literals]:
            token = decode(literal.token_id)
            lines.append(
                f"  offset {literal.offset:+d}: {token!r} (weight {literal.weight:.3f})"
            )
        return "\n".join(lines)
