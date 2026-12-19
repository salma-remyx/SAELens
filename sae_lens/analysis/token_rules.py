"""Executable token-rule annotations for SAE features.

Learns, for a single SAE feature, a monotone linear threshold function
(LTF) over (offset, token_id) literals: the rule fires at a position when
the weighted sum of literals matching within a surrounding context window
reaches its threshold. Weights are constrained to be non-negative, so a
rule reads directly as an explanation (its top literals are the tokens,
and their positions, that make the feature fire) and evaluates directly as
a per-token detector on held-out text at the feature's natural prevalence.

Adapted from "Executable annotations of SAE features" (arXiv:2612.29416v1),
which annotates whole dictionaries this way with no LLM in the pipeline.
The monotone-LTF-over-token-literals mechanism and natural-prevalence
evaluation follow the paper; the paper's dictionary-scale pipeline is
replaced by a per-feature fit that consumes the tensors a standard SAELens
analysis loop already produces -- token ids of shape (batch_size, seq_len)
(e.g. from ActivationsStore batches) and per-position feature firings
(e.g. ``sae.encode(activations)[..., feature_index] > 0``).
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TokenLiteral:
    """A context literal: does `token_id` sit `offset` positions away?"""

    offset: int
    token_id: int


@dataclass
class MonotoneTokenRule:
    """A monotone linear threshold function over (offset, token_id) literals.

    Fires at a position when the weighted sum of matching literals reaches
    `threshold`. All weights are non-negative, so firing is monotone in
    every literal.
    """

    weights: dict[TokenLiteral, float]
    threshold: float

    def detect(self, tokens: torch.Tensor) -> torch.Tensor:
        """Return per-position rule firings for tokens, shape (batch_size, seq_len)."""
        return _literal_scores(tokens, self.weights) >= self.threshold

    def top_literals(self, n: int = 10) -> list[tuple[TokenLiteral, float]]:
        """Return the `n` highest-weighted literals, largest weight first."""
        ranked = sorted(self.weights.items(), key=lambda item: item[1], reverse=True)
        return ranked[:n]


@dataclass(frozen=True)
class RuleMetrics:
    """Detection quality of a rule against feature firings on held-out tokens.

    Precision / recall / F1 are computed at the data's natural prevalence
    (the paper's headline metric, where LLM descriptions collapse);
    balanced_accuracy is included for comparison with balanced-accuracy
    autointerp evaluation.
    """

    f1: float
    precision: float
    recall: float
    balanced_accuracy: float
    feature_prevalence: float
    rule_prevalence: float


def fit_token_rule(
    tokens: torch.Tensor,
    firings: torch.Tensor,
    context_window: int = 10,
    max_literals: int = 200,
    min_literal_count: int = 2,
    steps: int = 300,
    lr: float = 0.5,
) -> MonotoneTokenRule:
    """Fit a monotone token rule that detects where a single feature fires.

    Candidate literals are mined from the context windows of firing
    positions (ranked by enrichment relative to their background rate),
    then weights are fitted by full-batch gradient descent on a
    class-weighted logistic loss projected onto the non-negative orthant,
    and the threshold is chosen to maximize F1 on the fitting data. Fitting
    only uses positions with a full context window available; evaluation
    via `detect` covers every position.

    Args:
        tokens: token ids, shape (batch_size, seq_len).
        firings: whether the feature fired at each position, shape
            (batch_size, seq_len).
        context_window: offsets -context_window..context_window mined
            around each position.
        max_literals: candidate literals kept, ranked by enrichment in
            firing contexts.
        min_literal_count: minimum occurrences in firing contexts for a
            literal to become a candidate.
        steps: projected-gradient steps.
        lr: gradient step size.

    Returns:
        The fitted rule. If the feature never fires, or no literal is
        enriched enough to become a candidate, a rule that never fires is
        returned.
    """
    start, end, pos_mask = _fit_positions(tokens, firings, context_window)
    n_positions = pos_mask.numel()
    n_pos = int(pos_mask.sum())
    if n_pos == 0:
        return MonotoneTokenRule(weights={}, threshold=float("inf"))

    vocab_size = int(tokens.max().item()) + 1
    candidates: list[tuple[TokenLiteral, int, float]] = []
    for offset in range(-context_window, context_window + 1):
        window = tokens[:, start + offset : end + offset].reshape(-1)
        all_counts = torch.bincount(window, minlength=vocab_size)
        pos_counts = torch.bincount(window[pos_mask], minlength=vocab_size)
        lift = pos_counts / n_pos / (all_counts / n_positions + 1e-12)
        for token_id in (pos_counts >= min_literal_count).nonzero().flatten().tolist():
            literal = TokenLiteral(offset, token_id)
            candidates.append(
                (literal, int(pos_counts[token_id]), float(lift[token_id]))
            )
    if not candidates:
        return MonotoneTokenRule(weights={}, threshold=float("inf"))
    candidates.sort(key=lambda candidate: candidate[2], reverse=True)
    candidates = candidates[:max_literals]

    literals = [candidate[0] for candidate in candidates]
    columns = [
        (tokens[:, start + literal.offset : end + literal.offset] == literal.token_id)
        .reshape(-1)
        .float()
        for literal in literals
    ]
    design = torch.stack(columns, dim=1)
    labels = pos_mask.float()

    # Balance the fit (the paper fits on balanced data) while scoring at
    # natural prevalence: weight the positive class by the negative:positive
    # ratio, capped so ultra-rare features do not destabilize the gradient.
    pos_weight = min((n_positions - n_pos) / n_pos, 100.0)
    weights = torch.zeros(len(literals))
    for _ in range(steps):
        sigmoid = torch.sigmoid(design @ weights)
        errors = (1 - labels) * sigmoid - pos_weight * labels * (1 - sigmoid)
        weights = torch.clamp(weights - lr * design.T @ errors / n_positions, min=0.0)
    if float(weights.max()) <= 0.0:
        return MonotoneTokenRule(weights={}, threshold=float("inf"))

    scores = design @ weights
    threshold = _best_f1_threshold(scores, pos_mask)
    max_weight = float(weights.max())
    rule_weights = {
        literal: float(weight)
        for literal, weight in zip(literals, weights.tolist(), strict=True)
        if weight >= 1e-6 * max_weight
    }
    return MonotoneTokenRule(weights=rule_weights, threshold=threshold)


def evaluate_rule(
    rule: MonotoneTokenRule, tokens: torch.Tensor, firings: torch.Tensor
) -> RuleMetrics:
    """Score a rule as a per-token detector of the feature on held-out tokens."""
    _validate_shapes(tokens, firings)
    preds = rule.detect(tokens)
    pos = firings.bool()
    tp = int((preds & pos).sum())
    fp = int((preds & ~pos).sum())
    fn = int((~preds & pos).sum())
    tn = int((~preds & ~pos).sum())
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    specificity = tn / (tn + fp) if tn + fp > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )
    total = tp + fp + fn + tn
    return RuleMetrics(
        f1=f1,
        precision=precision,
        recall=recall,
        balanced_accuracy=(recall + specificity) / 2,
        feature_prevalence=(tp + fn) / total,
        rule_prevalence=(tp + fp) / total,
    )


def _fit_positions(
    tokens: torch.Tensor, firings: torch.Tensor, context_window: int
) -> tuple[int, int, torch.Tensor]:
    _validate_shapes(tokens, firings)
    seq_len = tokens.shape[1]
    start, end = context_window, seq_len - context_window
    if end - start < 1:
        raise ValueError(
            f"seq_len ({seq_len}) must leave at least one position with a full "
            f"context window for context_window ({context_window})"
        )
    return start, end, firings.bool()[:, start:end].reshape(-1)


def _validate_shapes(tokens: torch.Tensor, firings: torch.Tensor) -> None:
    if tokens.ndim != 2 or firings.shape != tokens.shape:
        raise ValueError(
            "tokens and firings must both be (batch_size, seq_len); got "
            f"{tuple(tokens.shape)} and {tuple(firings.shape)}"
        )


def _best_f1_threshold(scores: torch.Tensor, pos_mask: torch.Tensor) -> float:
    """Pick the threshold maximizing F1 on the fitting scores."""
    unique_scores = torch.unique(scores)
    if unique_scores.numel() > 257:
        indices = torch.linspace(0, unique_scores.numel() - 1, 257).long()
        unique_scores = unique_scores[indices]
    # F1 only improves at breakpoints at or below a positive score, so make
    # sure every firing score is available as a candidate threshold.
    grid = torch.unique(torch.cat([unique_scores, scores[pos_mask]]))
    predictions = scores.unsqueeze(0) >= grid.unsqueeze(1)
    tp = (predictions & pos_mask).sum(dim=1).float()
    fp = (predictions & ~pos_mask).sum(dim=1).float()
    fn = (~predictions & pos_mask).sum(dim=1).float()
    f1s = 2 * tp / (2 * tp + fp + fn)
    return float(grid[int(torch.argmax(f1s))])


def _literal_scores(
    tokens: torch.Tensor, weights: dict[TokenLiteral, float]
) -> torch.Tensor:
    """Weighted literal-match scores per position, shape (batch_size, seq_len)."""
    if tokens.ndim != 2:
        raise ValueError(
            f"tokens must be (batch_size, seq_len); got {tuple(tokens.shape)}"
        )
    seq_len = tokens.shape[1]
    scores = torch.zeros(tokens.shape)
    for literal, weight in weights.items():
        offset = literal.offset
        if abs(offset) >= seq_len:
            continue
        if offset >= 0:
            scores[:, : seq_len - offset] += weight * (
                tokens[:, offset:] == literal.token_id
            )
        else:
            scores[:, -offset:] += weight * (
                tokens[:, : seq_len + offset] == literal.token_id
            )
    return scores
