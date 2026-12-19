"""Benchmark: executable token-rule annotations for SAE features.

Fits a monotone (offset, token_id) threshold rule per feature of a
randomly initialized StandardSAE over synthetic token streams, then
reports fit time, the recovered top literal, and held-out detection F1 at
each feature's natural prevalence -- the workflow from "Executable
annotations of SAE features" (arXiv:2612.29416v1), driven entirely through
SAE.encode with no LLM in the pipeline.
"""

from time import perf_counter

import torch

from sae_lens.analysis.token_rules import (
    TokenLiteral,
    evaluate_rule,
    fit_token_rule,
)
from sae_lens.saes.standard_sae import StandardSAE
from tests.helpers import build_sae_cfg, random_params

# feature k fires at position p iff triggers[k] sits triggers[k][0] away
TRIGGERS = [(0, 11), (-2, 7), (1, 29), (3, 41)]


def make_batch(
    sae: StandardSAE, basis: torch.Tensor, batch_size: int, seq_len: int
) -> tuple[torch.Tensor, torch.Tensor]:
    vocab_size = 48
    tokens = torch.randint(0, vocab_size, (batch_size, seq_len))
    n_features = len(TRIGGERS)
    fire = torch.zeros(batch_size, seq_len, n_features, dtype=torch.bool)
    for feature_index, (offset, trigger) in enumerate(TRIGGERS):
        if offset >= 0:
            fire[:, : seq_len - offset, feature_index] = tokens[:, offset:] == trigger
        else:
            fire[:, -offset:, feature_index] = tokens[:, : seq_len + offset] == trigger
    # each crafted feature direction is a basis vector, biased slightly
    # below zero so the channel stays exactly off unless it fires
    acts = (5.0 * fire.float() - 0.05) @ basis.T
    firings = sae.encode(acts)[..., :n_features] > 0
    assert torch.equal(firings, fire)
    return tokens, firings


def test_token_rule_annotation_workflow():
    d_in = 64
    sae = StandardSAE(build_sae_cfg(d_in=d_in, d_sae=128, apply_b_dec_to_input=False))
    random_params(sae)
    basis, _ = torch.linalg.qr(torch.randn(d_in, len(TRIGGERS)))
    sae.W_enc.data[:, : len(TRIGGERS)] = basis
    sae.b_enc.data.zero_()

    train_tokens, train_firings = make_batch(sae, basis, 16, 256)
    eval_tokens, eval_firings = make_batch(sae, basis, 8, 256)

    for feature_index, (offset, trigger) in enumerate(TRIGGERS):
        start = perf_counter()
        rule = fit_token_rule(
            train_tokens, train_firings[..., feature_index], context_window=4
        )
        fit_seconds = perf_counter() - start
        metrics = evaluate_rule(rule, eval_tokens, eval_firings[..., feature_index])
        top_literal, top_weight = rule.top_literals(1)[0]
        print(
            f"feature {feature_index}: true trigger "
            f"(offset={offset}, token={trigger}), recovered "
            f"{top_literal} (weight {top_weight:.3f}), "
            f"F1 at natural prevalence {metrics.f1:.3f} "
            f"(feature prevalence {metrics.feature_prevalence:.4f}, "
            f"balanced accuracy {metrics.balanced_accuracy:.3f}), "
            f"fit in {fit_seconds:.3f}s"
        )
        assert top_literal == TokenLiteral(offset, trigger)
        assert metrics.f1 >= 0.98
