import math
from functools import partial
from typing import Any

import pytest
import torch
from datasets import Dataset
from transformer_lens import HookedTransformer

from sae_lens.analysis.ablation_effect_sparsity import (
    get_ablation_effect_sparsity,
    logit_diff_effect_sparsity,
)
from sae_lens.evals import EvalConfig, run_evals
from sae_lens.saes.standard_sae import StandardSAE, StandardTrainingSAE
from sae_lens.training.activation_scaler import ActivationScaler
from sae_lens.training.activations_store import ActivationsStore
from tests.helpers import build_runner_cfg, random_params


@pytest.fixture
def example_dataset() -> Dataset:
    return Dataset.from_list(
        [
            {"text": "hello world1"},
            {"text": "hello world2"},
            {"text": "hello world3"},
        ]
        * 20
    )


def test_logit_diff_effect_sparsity_constant_shift_is_zero():
    constant_shift = torch.full((4, 100), 3.7)

    assert logit_diff_effect_sparsity(constant_shift) == pytest.approx(0.0)


def test_logit_diff_effect_sparsity_single_affected_logit_per_token():
    # Only one vocab entry moves per token, so the effective number of affected
    # logits is exactly 1 out of 128.
    logit_diff = torch.zeros(8, 128)
    logit_diff[:, 0] = 2.5

    assert logit_diff_effect_sparsity(logit_diff) == pytest.approx(1 / 128)


def test_logit_diff_effect_sparsity_is_invariant_to_per_token_shift():
    base = torch.randn(6, 200)
    per_token_shifts = torch.randn(6, 1) * 5.0

    assert logit_diff_effect_sparsity(base + per_token_shifts) == pytest.approx(
        logit_diff_effect_sparsity(base), rel=1e-6
    )


def test_logit_diff_effect_sparsity_gaussian_diffs_match_random_baseline():
    # For iid Gaussian differences, (E|x|)^2 / E[x^2] = 2/pi, so a perturbation
    # of every logit scores the random baseline 2/pi ~ 0.637.
    logit_diff = torch.randn(4000, 512)

    assert logit_diff_effect_sparsity(logit_diff) == pytest.approx(
        2 / math.pi, abs=0.01
    )


def test_get_ablation_effect_sparsity_matches_manual_computation(
    ts_model: HookedTransformer, example_dataset: Dataset
):
    hook_name = "blocks.1.hook_resid_pre"
    cfg = build_runner_cfg(hook_name=hook_name, d_in=64)
    training_sae = StandardTrainingSAE.from_dict(cfg.get_training_sae_cfg_dict())
    sae = StandardSAE.from_dict(training_sae.cfg.get_inference_sae_cfg_dict())
    random_params(sae)
    store = ActivationsStore.from_config(
        ts_model, cfg, override_dataset=example_dataset
    )
    batch_tokens = store.get_batch_tokens(4)
    n_future_tokens = 4
    max_ablation_sites = 8

    metrics = get_ablation_effect_sparsity(
        sae=sae,
        model=ts_model,
        activation_scaler=ActivationScaler(None),
        batch_tokens=batch_tokens,
        max_ablation_sites=max_ablation_sites,
        n_future_tokens=n_future_tokens,
    )

    # Recompute the metric by hand: encode the hook activations, pick the same
    # top-magnitude sites, and diff logits with each site zeroed.
    _, cache = ts_model.run_with_cache(batch_tokens, names_filter=[hook_name])
    latents = sae.encode(cache[hook_name].to(sae.device))
    n_sites = min(max_ablation_sites, int(latents.count_nonzero().item()))
    assert metrics["ablation_effect_sparsity_num_sites"] == n_sites

    def decode_latents_hook(
        acts: torch.Tensor,
        hook: Any,  # noqa: ARG001
        latents_to_decode: torch.Tensor,
    ) -> torch.Tensor:
        return sae.decode(latents_to_decode).to(acts.dtype)

    baseline_logits = ts_model.run_with_hooks(
        batch_tokens,
        return_type="logits",
        fwd_hooks=[
            (
                hook_name,
                partial(decode_latents_hook, latents_to_decode=latents),
            )
        ],
    )
    top_indices = torch.topk(latents.flatten(), n_sites).indices
    site_indices = torch.unravel_index(top_indices, latents.shape)

    expected_sparsity_sum = 0.0
    for batch_index, position_index, latent_index in zip(
        *(index.tolist() for index in site_indices), strict=True
    ):
        ablated_latents = latents.clone()
        ablated_latents[batch_index, position_index, latent_index] = 0.0
        ablated_logits = ts_model.run_with_hooks(
            batch_tokens,
            return_type="logits",
            fwd_hooks=[
                (
                    hook_name,
                    partial(decode_latents_hook, latents_to_decode=ablated_latents),
                )
            ],
        )
        logit_diff = (
            ablated_logits[
                batch_index, position_index : position_index + n_future_tokens
            ]
            - baseline_logits[
                batch_index, position_index : position_index + n_future_tokens
            ]
        )
        centered = logit_diff - logit_diff.median(dim=-1, keepdim=True).values
        l1_norm = centered.abs().sum()
        l2_norm = centered.pow(2).sum().sqrt()
        expected_sparsity_sum += (l1_norm / l2_norm).pow(2).item() / centered.numel()

    assert metrics["ablation_effect_sparsity"] == pytest.approx(
        expected_sparsity_sum / n_sites, rel=1e-5
    )


def test_run_evals_computes_ablation_effect_sparsity(
    ts_model: HookedTransformer, example_dataset: Dataset
):
    cfg = build_runner_cfg(hook_name="blocks.1.hook_resid_pre", d_in=64)
    training_sae = StandardTrainingSAE.from_dict(cfg.get_training_sae_cfg_dict())
    sae = StandardSAE.from_dict(training_sae.cfg.get_inference_sae_cfg_dict())
    random_params(sae)
    store = ActivationsStore.from_config(
        ts_model, cfg, override_dataset=example_dataset
    )

    eval_metrics, _ = run_evals(
        sae=sae,
        activation_store=store,
        model=ts_model,
        activation_scaler=ActivationScaler(),
        eval_config=EvalConfig(
            compute_ablation_sparsity=True,
            n_eval_ablation_sparsity_batches=1,
            max_ablation_sites_per_batch=4,
            batch_size_prompts=2,
        ),
    )

    assert set(eval_metrics.keys()) == {"sparsity", "token_stats"}
    assert 0.0 < eval_metrics["sparsity"]["ablation_effect_sparsity"] < 1.0
    assert eval_metrics["sparsity"]["ablation_effect_sparsity_num_sites"] > 0

    eval_metrics_disabled, _ = run_evals(
        sae=sae,
        activation_store=store,
        model=ts_model,
        activation_scaler=ActivationScaler(),
        eval_config=EvalConfig(batch_size_prompts=2),
    )

    assert "sparsity" not in eval_metrics_disabled
