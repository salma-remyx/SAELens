"""Identification and steering of reasoning-related SAE features.

Reasoning LLMs (e.g. DeepSeek-R1) consistently use a small vocabulary of
introspective words ("wait", "maybe", "alternatively") at moments of
uncertainty, exploration and reflection. This module implements ReasonScore,
a per-feature metric that identifies SAE features whose activation mass is
concentrated in context windows around those words, plus a steering hook that
amplifies a chosen feature along its decoder direction during generation.

Adapted from "I Have Covered All the Bases Here: Interpreting Reasoning
Features in Large Language Models via Sparse Autoencoders" (Galichin et al.,
https://arxiv.org/abs/2503.18878). ReasonScore follows Equations 3-6 and the
steering hook follows Equation 7 of the paper. The paper's corpus-scale
vocabulary derivation and its benchmark evaluation pipeline are out of scope:
the shipped vocabulary is the paper's final ten-word list, and the metric runs
directly on activations collected with existing SAELens tooling
(``HookedSAETransformer.run_with_cache_with_saes`` or ``SAE.encode``).

A typical workflow:

1. Collect SAE feature activations with shape (batch, seq, num_features) and
   the matching token strings for a corpus of reasoning traces.
2. Score features with ``compute_reason_scores`` and keep the top ones with
   ``select_reasoning_features`` (paper default: 0.997 quantile).
3. Amplify or suppress a selected feature during generation with
   ``make_feature_steering_hook``.
"""

import math
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from transformer_lens.hook_points import HookPoint

from sae_lens.saes.sae import SAE

REASONING_VOCABULARY = (
    "alternatively",
    "hmm",
    "maybe",
    "wait",
    "perhaps",
    "let me",
    "therefore",
    "however",
    "but",
    "another",
)
# The paper tracks "but" and "another" only in their capitalized forms, since
# the lowercase variants appear predominantly in non-reasoning contexts.
_CAPITALIZED_ONLY_WORDS = frozenset({"but", "another"})


def _word_variant_forms(word: str) -> list[list[str]]:
    """Surface forms of a vocabulary word, each as a sequence of token strings."""
    if word in _CAPITALIZED_ONLY_WORDS:
        return [word.capitalize().split(" ")]
    return [form.split(" ") for form in (word, word.capitalize())]


def find_reasoning_token_masks(
    tokens: Sequence[Sequence[str]],
    vocabulary: Sequence[str] = REASONING_VOCABULARY,
) -> dict[str, torch.Tensor]:
    """Find token positions where each vocabulary word occurs.

    Each word is matched through its surface variants: the lowercase and the
    capitalized form, compared against each token with leading whitespace
    stripped (so " wait", "Wait" and "wait" all match "wait"). Words tracked
    only in capitalized form ("but", "another") never match their lowercase
    variants, and multi-word entries such as "let me" only match when the
    whole phrase appears in consecutive tokens.

    Args:
        tokens: Token strings with shape (batch, seq), e.g. from
            ``model.to_str_tokens``. All sequences must have the same length.
        vocabulary: Words to search for.

    Returns:
        Boolean masks with shape (batch, seq), one per vocabulary word, True
        at each position where the word occurs (for phrases, at the first
        token of the phrase).
    """
    if len(tokens) == 0:
        raise ValueError("tokens must contain at least one sequence")
    seq_len = len(tokens[0])
    if any(len(sequence) != seq_len for sequence in tokens):
        raise ValueError("all token sequences must have the same length")
    stripped = [[token.lstrip() for token in sequence] for sequence in tokens]
    masks = {
        word: torch.zeros(len(tokens), seq_len, dtype=torch.bool)
        for word in vocabulary
    }
    for word in vocabulary:
        mask = masks[word]
        for form in _word_variant_forms(word):
            for batch_index, sequence in enumerate(stripped):
                for position in range(len(sequence) - len(form) + 1):
                    if sequence[position : position + len(form)] == form:
                        mask[batch_index, position] = True
    return masks


def expand_reasoning_mask(
    mask: torch.Tensor,
    before: int = 2,
    after: int = 3,
) -> torch.Tensor:
    """Dilate a boolean token mask with an asymmetric context window.

    A position is True in the output if the input mask is True anywhere in
    ``[position - before, position + after]``, clamped to the sequence
    boundaries. ReasonScore uses windows of 2 preceding and 3 subsequent
    tokens around each reasoning word.

    Args:
        mask: Boolean mask with shape (batch, seq).
        before: Number of positions to extend backwards.
        after: Number of positions to extend forwards.

    Returns:
        Dilated boolean mask with shape (batch, seq).
    """
    if before < 0 or after < 0:
        raise ValueError("window bounds must be non-negative")
    if before == 0 and after == 0:
        return mask
    width = before + after + 1
    # Padding left by `after` and right by `before` makes the pooling window
    # of each output position cover matches in [position - before,
    # position + after].
    padded = F.pad(mask.float().unsqueeze(1), (after, before))
    return F.max_pool1d(padded, kernel_size=width, stride=1).squeeze(1).bool()


def compute_reason_scores(
    feature_activations: torch.Tensor,
    tokens: Sequence[Sequence[str]],
    vocabulary: Sequence[str] = REASONING_VOCABULARY,
    window_before: int = 2,
    window_after: int = 3,
    alpha: float = 0.7,
) -> torch.Tensor:
    """Compute the ReasonScore of every SAE feature (Equations 3-5).

    Token positions within the context window of a vocabulary word form the
    reasoning dataset, and all other positions form the non-reasoning
    dataset. For each feature, its share of the total activation mass on the
    reasoning dataset (normalized across features) is multiplied by an
    entropy penalty that discounts features firing on only a small subset of
    the vocabulary, and its mass share on the non-reasoning dataset is
    subtracted.

    Args:
        feature_activations: Feature activations with shape
            (batch, seq, num_features), e.g. from ``SAE.encode`` or the
            ``hook_sae_acts_post`` cache of ``run_with_cache_with_saes``.
        tokens: Token strings with shape (batch, seq) matching the
            activations.
        vocabulary: Reasoning words whose windows define the dataset split.
        window_before: Tokens included before each matched word.
        window_after: Tokens included after each matched word.
        alpha: Exponent of the entropy penalty, trading off specificity
            (small values) against generalization (large values); 0.7 follows
            the paper.

    Returns:
        ReasonScore per feature with shape (num_features,). Features with no
        activation mass receive a score of zero from the corresponding term.
    """
    if len(vocabulary) < 2:
        raise ValueError("vocabulary must contain at least two words")
    if feature_activations.dim() != 3:
        raise ValueError(
            "feature_activations must have shape (batch, seq, num_features)"
        )
    batch, seq_len, num_features = feature_activations.shape
    if len(tokens) != batch or any(len(s) != seq_len for s in tokens):
        raise ValueError(
            f"tokens must have shape ({batch}, {seq_len}) to match "
            "feature_activations"
        )
    device = feature_activations.device
    word_masks = find_reasoning_token_masks(tokens, vocabulary)
    word_windows = torch.stack(
        [
            expand_reasoning_mask(word_masks[word], window_before, window_after)
            for word in vocabulary
        ]
    ).to(device)  # (num_words, batch, seq)
    word_windows_flat = word_windows.reshape(len(vocabulary), -1)
    reasoning_window = word_windows.any(dim=0).reshape(-1)
    flat_activations = feature_activations.float().reshape(-1, num_features)

    def _mean_on(window: torch.Tensor) -> torch.Tensor:
        selected = flat_activations[window]
        if selected.numel() == 0:
            return torch.zeros(num_features, device=device)
        return selected.mean(dim=0)

    def _shares(means: torch.Tensor) -> torch.Tensor:
        total = means.sum()
        if total <= 0:
            return torch.zeros_like(means)
        return means / total

    mean_reasoning = _mean_on(reasoning_window)
    mean_other = _mean_on(~reasoning_window)
    word_means = torch.stack(
        [_mean_on(word_window) for word_window in word_windows_flat]
    )  # (num_words, num_features)

    # Normalized entropy of the per-word mean activations (Equation 4),
    # with the conventions 0 * log(0) = 0 and H_i = 0 when feature i never
    # fires on any vocabulary window.
    word_totals = word_means.sum(dim=0)  # (num_features,)
    safe_totals = word_totals.clamp_min(torch.finfo(word_means.dtype).tiny)
    probs = word_means / safe_totals.unsqueeze(0)
    log_probs = torch.where(probs > 0, probs, torch.ones_like(probs)).log()
    entropy = -(probs * log_probs).sum(dim=0) / math.log(len(vocabulary))
    entropy = torch.where(word_totals > 0, entropy, torch.zeros_like(entropy))

    return _shares(mean_reasoning) * entropy.pow(alpha) - _shares(mean_other)


def select_reasoning_features(
    reason_scores: torch.Tensor,
    quantile: float = 0.997,
) -> torch.Tensor:
    """Select features whose ReasonScore exceeds a quantile cutoff (Equation 6).

    Args:
        reason_scores: Per-feature scores with shape (num_features,).
        quantile: Cutoff quantile of the score distribution; 0.997 follows
            the paper and yielded 200 features out of 65,536.

    Returns:
        Indices of features with a score strictly greater than the quantile,
        in increasing order.
    """
    threshold = torch.quantile(reason_scores.float(), quantile)
    return torch.where(reason_scores > threshold)[0]


def make_feature_steering_hook(
    sae: SAE[Any],
    feature_index: int,
    feature_max_activation: float,
    steering_strength: float = 2.0,
) -> Callable[[torch.Tensor, HookPoint], torch.Tensor]:
    """Create a hook steering activations along a feature's decoder direction.

    Implements Equation 7 of the paper: at every position the SAE input x is
    replaced by ``x + steering_strength * feature_max_activation * W_dec[i]``
    where ``W_dec[i]`` is the decoder direction of the feature and
    ``feature_max_activation`` is its maximum activation over a reference
    corpus (e.g. ``feature_activations[:, :, i].amax()``). Steering strengths
    in [1, 3] (default 2) were found to alter reasoning behaviour without
    damaging capabilities; negative strengths suppress the feature.

    The hook can be registered on the SAE's ``"hook_sae_input"`` hook point
    (``sae.add_perma_hook("hook_sae_input", hook)``) or passed to
    ``HookedSAETransformer.run_with_hooks_with_saes`` under the name
    ``f"{sae.cfg.hook_name}.hook_sae_input"``.

    Args:
        sae: SAE providing the decoder direction, which is captured (with
            its dtype and device) when the hook is created.
        feature_index: Index of the feature to steer.
        feature_max_activation: Maximum activation of the feature, estimated
            on a reference corpus.
        steering_strength: Multiplier controlling the intervention strength.

    Returns:
        Hook that adds the scaled decoder direction to its input tensor.
    """
    scale = steering_strength * feature_max_activation
    direction = sae.W_dec[feature_index].detach()

    def steering_hook(activations: torch.Tensor, hook: HookPoint) -> torch.Tensor:  # noqa: ARG001
        return activations + scale * direction

    return steering_hook
