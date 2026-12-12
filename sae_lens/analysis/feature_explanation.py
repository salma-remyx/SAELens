"""Stagnation-aware iterative explanation of SAE features.

Adapted from CAFE: Cost-efficient Agentic Explanation of SAE Features via
Stagnation-aware Early Stopping (https://arxiv.org/abs/2612.17119v1).

Agentic feature explainers refine an explanation hypothesis over many
rounds, scoring each candidate against activation examples. Refinement often
keeps running long after the score has plateaued, spending LLM tokens for
marginal gains. The control loop implemented here adds the two signals from
the paper:

- a stagnation-aware handoff rule that stops refinement once the activation
  score improves by less than ``min_score_improvement`` for ``patience``
  consecutive rounds, and
- TokenChange, a parameter-free output-side measure of how much the
  explanation text moved between rounds, used both as a complementary
  early-stop signal and to verify that the terminal explanation has settled.

The LLM backend is deliberately not part of this module: callers inject a
``generate_explanation`` callable (which may wrap any chat model and is free
to condition on the previous hypothesis and its score) and a
``score_explanation`` callable (which may wrap activation-based scoring,
e.g. correlating activations the explanation predicts with the measured
ones). The loop handles the rest, including the bookkeeping needed to
compare its token spend against a fixed-budget run.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

_WORD_RE = re.compile(r"[a-z0-9']+")

# Boilerplate words shared by almost every explanation ("this feature
# activates on ...") carry no signal about whether the hypothesis moved, so
# TokenChange ignores them.
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "for",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "when",
        "where",
        "which",
        "with",
    }
)


@dataclass
class ActivationExample:
    """A tokenized context and the feature's activations on it."""

    tokens: list[str]
    values: list[float]


ExplanationGenerator = Callable[
    [Sequence[ActivationExample], str | None, float | None], str
]
ExplanationScorer = Callable[[str, Sequence[ActivationExample]], float]


@dataclass
class ExplanationOutcome:
    """Result of one stagnation-aware explanation run.

    Attributes:
        explanation: Best-scoring explanation seen across all rounds.
        score: Activation score of ``explanation``.
        rounds: Number of generation rounds executed (one LLM round per
            call to ``generate_explanation``), the handle for comparing
            token spend against a fixed-budget run.
        stop_reason: Why refinement ended: ``"score_stagnation"`` (handoff
            rule fired), ``"token_stagnation"`` (TokenChange settled), or
            ``"max_rounds"`` (budget exhausted).
        token_change: TokenChange between the last two generated
            explanations (0.0 when only round 0 ran).
        verified: Whether output-side evidence agrees with stopping, i.e.
            at least one refinement ran and the final one left the
            explanation text below ``token_change_threshold``.
    """

    explanation: str
    score: float
    rounds: int
    stop_reason: str
    token_change: float
    verified: bool


def _content_tokens(text: str) -> set[str]:
    return {
        token for token in _WORD_RE.findall(text.lower()) if token not in _STOPWORDS
    }


def token_change(previous: str, current: str) -> float:
    """Measure how much one explanation's content differs from another.

    Returns the fraction of content tokens (case-folded words, minus common
    stopwords) that appear in only one of the two texts: 0.0 for texts that
    say the same thing and 1.0 for texts with no content word in common.
    Small values indicate the explanation has settled.
    """
    previous_tokens = _content_tokens(previous)
    current_tokens = _content_tokens(current)
    union = previous_tokens | current_tokens
    if not union:
        return 0.0
    return len(previous_tokens ^ current_tokens) / len(union)


def explain_feature(
    examples: Sequence[ActivationExample],
    generate_explanation: ExplanationGenerator,
    score_explanation: ExplanationScorer,
    max_rounds: int = 6,
    patience: int = 2,
    min_score_improvement: float = 0.02,
    token_change_threshold: float = 0.5,
) -> ExplanationOutcome:
    """Refine an explanation of a feature until refinement stops paying off.

    Round 0 asks ``generate_explanation`` for an initial hypothesis from the
    activation examples alone. Every later round hands it the best hypothesis
    so far and its score, scores the candidate with ``score_explanation``,
    and keeps whichever explanation scores higher. Refinement stops early on
    either stagnation signal — the score-side handoff rule or TokenChange
    settling below ``token_change_threshold`` — and otherwise at
    ``max_rounds``.
    """
    if max_rounds < 1:
        raise ValueError(f"max_rounds must be >= 1, got {max_rounds}")
    if patience < 1:
        raise ValueError(f"patience must be >= 1, got {patience}")

    latest = generate_explanation(examples, None, None)
    best_explanation = latest
    best_score = score_explanation(latest, examples)
    rounds = 1
    score_stall = 0
    text_stall = 0
    change = 0.0
    stop_reason = "max_rounds"

    while rounds < max_rounds:
        candidate = generate_explanation(examples, best_explanation, best_score)
        candidate_score = score_explanation(candidate, examples)
        change = token_change(latest, candidate)
        rounds += 1

        improvement = candidate_score - best_score
        if candidate_score > best_score:
            best_explanation = candidate
            best_score = candidate_score

        score_stall = score_stall + 1 if improvement < min_score_improvement else 0
        text_stall = text_stall + 1 if change < token_change_threshold else 0
        latest = candidate

        if score_stall >= patience:
            stop_reason = "score_stagnation"
            break
        if text_stall >= patience:
            stop_reason = "token_stagnation"
            break

    return ExplanationOutcome(
        explanation=best_explanation,
        score=best_score,
        rounds=rounds,
        stop_reason=stop_reason,
        token_change=change,
        verified=rounds > 1 and change < token_change_threshold,
    )
