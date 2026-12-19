import pytest
import torch

from sae_lens.analysis.token_rules import (
    MonotoneTokenRule,
    TokenLiteral,
    evaluate_rule,
    fit_token_rule,
)
from sae_lens.saes.standard_sae import StandardSAE
from tests.helpers import build_sae_cfg, random_params


def _and_rule_streams(
    batch_size: int, seq_len: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random tokens plus a boilerplate token at one in three positions.

    The feature fires at position p iff token 3 sits at p - 1 and token 5
    sits at p + 2.
    """
    tokens = torch.randint(0, 7, (batch_size, seq_len))
    tokens[:, ::3] = 7
    firings = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    firings[:, 1 : seq_len - 2] = (tokens[:, : seq_len - 3] == 3) & (tokens[:, 3:] == 5)
    return tokens, firings


def test_fit_recovers_rule_over_two_offsets_and_ignores_boilerplate():
    train_tokens, train_firings = _and_rule_streams(32, 512)
    eval_tokens, eval_firings = _and_rule_streams(16, 512)

    rule = fit_token_rule(train_tokens, train_firings, context_window=3)
    metrics = evaluate_rule(rule, eval_tokens, eval_firings)

    assert metrics.f1 == pytest.approx(1.0)
    assert metrics.precision == pytest.approx(1.0)
    assert metrics.recall == pytest.approx(1.0)
    true_weights = [
        rule.weights[TokenLiteral(-1, 3)],
        rule.weights[TokenLiteral(2, 5)],
    ]
    # the boilerplate token (7, one in three positions) is uninformative, so
    # every literal it defines must stay well below either true literal
    for offset in range(-3, 4):
        assert rule.weights.get(TokenLiteral(offset, 7), 0.0) < 0.5 * min(true_weights)


def test_evaluate_rule_matches_hand_computed_counts():
    tokens = torch.tensor([[0, 1, 2, 0]])
    firings = torch.tensor([[True, False, False, False]])
    rule = MonotoneTokenRule(weights={TokenLiteral(0, 0): 1.0}, threshold=1.0)

    metrics = evaluate_rule(rule, tokens, firings)

    # predictions are [True, False, False, True]:
    # tp=1, fp=1, fn=0, tn=2
    assert metrics.precision == pytest.approx(0.5)
    assert metrics.recall == pytest.approx(1.0)
    assert metrics.f1 == pytest.approx(2 / 3)
    assert metrics.balanced_accuracy == pytest.approx((1 + 2 / 3) / 2)
    assert metrics.feature_prevalence == pytest.approx(0.25)
    assert metrics.rule_prevalence == pytest.approx(0.5)

    never_fires = MonotoneTokenRule(weights={}, threshold=float("inf"))
    assert evaluate_rule(never_fires, tokens, firings).f1 == pytest.approx(0.0)


def test_rule_tracks_sae_feature_channel_through_encode():
    cfg = build_sae_cfg(d_in=32, d_sae=64, apply_b_dec_to_input=False)
    sae = StandardSAE(cfg)
    random_params(sae)
    sae.b_enc.data.zero_()
    feature_index = 5
    trigger = 7
    direction = sae.W_enc[:, feature_index].detach()
    direction = direction / direction.norm()

    def make_batch(
        batch_size: int, seq_len: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens = torch.randint(0, 16, (batch_size, seq_len))
        acts = torch.randn(batch_size, seq_len, 32)
        acts -= (acts @ direction).unsqueeze(-1) * direction
        acts -= 0.5 * direction
        fire = tokens == trigger
        acts[fire] = 5.0 * direction
        firings = sae.encode(acts)[..., feature_index] > 0
        return tokens, firings, fire

    train_tokens, train_firings, train_fire = make_batch(8, 128)
    eval_tokens, eval_firings, _ = make_batch(8, 128)
    # the crafted channel really is a token detector through StandardSAE.encode
    assert torch.equal(train_firings, train_fire)

    rule = fit_token_rule(train_tokens, train_firings, context_window=2)
    metrics = evaluate_rule(rule, eval_tokens, eval_firings)

    assert metrics.f1 == pytest.approx(1.0)
    assert rule.top_literals(1)[0][0] == TokenLiteral(0, trigger)
