"""Typical two-axis trustworthiness workflow over the public eval API.

Runs the source-free scope check and the recovery-gap probe from
sae_lens.trustworthiness_evals over a wide ReLU SAE and a TopK SAE, the way an
analysis of a trained checkpoint would: feed a batch of activations plus a
concept direction, read both axes off the returned metric groups.
"""

import pytest
import torch

from sae_lens.saes.standard_sae import StandardSAE
from sae_lens.saes.topk_sae import TopKSAE
from sae_lens.trustworthiness_evals import get_trustworthiness_metrics
from tests.helpers import build_sae_cfg, build_topk_sae_cfg, random_params

SCOPE_KEYS = [
    "probe_rel_err_mean",
    "reference_rel_err_mean",
    "delta_rel_err",
    "delta_rel_err_ci_low",
    "delta_rel_err_ci_high",
    "in_scope_fraction",
    "in_scope",
]

RECOVERY_GAP_KEYS = [
    "k",
    "full_code_decodability",
    "surfaced_decodability",
    "random_decodability_mean",
    "recovery_gap",
    "recovery_gap_ci_low",
    "recovery_gap_ci_high",
    "random_permutation_p_value",
    "surfaced_set_carries_concept",
]


def test_typical_trustworthiness_workflow_on_a_wide_relu_sae():
    sae = StandardSAE(build_sae_cfg(d_in=64, d_sae=256, apply_b_dec_to_input=False))
    random_params(sae)
    activations = torch.randn(2000, 64)
    concept_direction = torch.randn(64)

    metrics = get_trustworthiness_metrics(
        sae, activations, concept_direction, k=16, concept_scale=8.0
    )

    scope = metrics["scope"]
    recovery_gap = metrics["recovery_gap"]
    assert list(scope) == SCOPE_KEYS
    assert list(recovery_gap) == RECOVERY_GAP_KEYS

    # the reported aggregates are the ones the axes are read from; both means
    # are large for an untrained SAE, so allow float32 slop scaled to them
    slop = 1e-4 * (
        abs(scope["probe_rel_err_mean"]) + abs(scope["reference_rel_err_mean"])
    )
    assert scope["delta_rel_err"] == pytest.approx(
        scope["probe_rel_err_mean"] - scope["reference_rel_err_mean"], abs=slop
    )
    assert scope["in_scope"] == (
        scope["delta_rel_err_ci_high"] <= 0.05
    )
    assert recovery_gap["recovery_gap"] == pytest.approx(
        recovery_gap["full_code_decodability"]
        - recovery_gap["surfaced_decodability"],
        abs=1e-6,
    )
    assert 0.0 <= scope["in_scope_fraction"] <= 1.0
    assert 0.0 <= recovery_gap["random_permutation_p_value"] <= 1.0
    assert recovery_gap["k"] == 16

    print("scope:", scope)
    print("recovery_gap:", recovery_gap)


def test_typical_trustworthiness_workflow_on_a_topk_sae():
    # a TopK SAE already surfaces its whole code, so the surfaced top-k is the
    # full code and there is no recovery gap to report at matching k
    sae = TopKSAE(
        build_topk_sae_cfg(d_in=64, d_sae=256, k=32, apply_b_dec_to_input=False)
    )
    random_params(sae)
    activations = torch.randn(1000, 64)

    metrics = get_trustworthiness_metrics(
        sae, activations, torch.randn(64), k=32, concept_scale=8.0
    )

    assert metrics["recovery_gap"]["recovery_gap"] == pytest.approx(0.0, abs=1e-7)
    assert list(metrics["scope"]) == SCOPE_KEYS
