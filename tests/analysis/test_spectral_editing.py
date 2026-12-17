from typing import Any

import pytest
import torch
from transformer_lens.HookedTransformer import HookedTransformerConfig

from sae_lens.analysis import SpectralEditor, spectral_editing_fwd_hooks
from sae_lens.analysis.hooked_sae_transformer import HookedSAETransformer
from tests.helpers import assert_close, assert_not_close


def fit_editor_with_cross_covariances(
    positive_cov: torch.Tensor, negative_cov: torch.Tensor, variance_ratio: float
) -> SpectralEditor:
    """Fits an editor whose cross-covariances are exactly the given matrices.

    With neutral = sqrt(n) * I, the fitted cross-covariance
    neutral.T @ labelled / n equals labelled / sqrt(n).
    """
    scale = positive_cov.shape[0] ** 0.5
    neutral = torch.eye(positive_cov.shape[0]) * scale
    return SpectralEditor(variance_ratio).fit(
        neutral, positive_cov * scale, negative_cov * scale
    )


@pytest.fixture(scope="module")
def model() -> HookedSAETransformer:
    cfg = HookedTransformerConfig(
        d_model=16,
        d_head=4,
        n_heads=2,
        d_mlp=32,
        n_layers=2,
        n_ctx=32,
        d_vocab=64,
        device="cpu",
    )
    return HookedSAETransformer(cfg)


def last_token_activations(
    model: HookedSAETransformer, act_name: str, sequences: torch.Tensor
) -> torch.Tensor:
    _, cache = model.run_with_cache(sequences)
    return cache[act_name][:, -1, :]


def test_projections_split_spectrum_at_variance_ratio():
    d_model = 6
    # sigma^2 sums to 30.3125: the top 3 cover 0.9567 >= 0.9 > 0.8248 (top 2).
    singular_values = torch.tensor([4.0, 3.0, 2.0, 1.0, 0.5, 0.25])
    positive_q, _ = torch.linalg.qr(torch.randn(d_model, d_model))
    negative_q, _ = torch.linalg.qr(torch.randn(d_model, d_model))

    editor = fit_editor_with_cross_covariances(
        positive_q @ torch.diag(singular_values),
        negative_q @ torch.diag(singular_values),
        variance_ratio=0.9,
    )

    assert editor.positive_rank == 3
    assert editor.negative_rank == d_model - 3
    assert_close(editor.positive_projection, positive_q[:, :3] @ positive_q[:, :3].T)
    assert_close(editor.negative_projection, negative_q[:, 3:] @ negative_q[:, 3:].T)


def test_edit_removes_directions_of_maximal_negative_covariance():
    d_model = 6
    # sigma^2 = (81, 9, ...): the top direction alone covers 0.887 >= 0.5.
    singular_values = torch.tensor([9.0, 3.0, 1.0, 0.5, 0.25, 0.1])
    negative_q, _ = torch.linalg.qr(torch.randn(d_model, d_model))

    editor = fit_editor_with_cross_covariances(
        torch.randn(d_model, d_model),
        negative_q @ torch.diag(singular_values),
        variance_ratio=0.5,
    )

    activations = torch.randn(16, d_model)
    residual = activations @ editor.negative_projection
    # atol only covers the float32 precision of the fitted SVD.
    assert_close(residual @ negative_q[:, 0], torch.zeros(16), atol=1e-6)


def test_edit_preserves_per_coordinate_norm_over_the_sequence():
    editor = SpectralEditor(variance_ratio=0.9).fit(
        torch.randn(64, 16), torch.randn(64, 16), torch.randn(64, 16)
    )

    activations = torch.randn(4, 12, 16)
    edited = editor.edit(activations)

    assert_close(
        edited.pow(2).sum(dim=-2).sqrt(), activations.pow(2).sum(dim=-2).sqrt()
    )
    assert_not_close(edited, activations)


def test_spectral_editing_hooks_edit_mlp_outputs(model: HookedSAETransformer):
    act_name = "blocks.1.hook_mlp_out"
    prompts = torch.randint(0, model.cfg.d_vocab, (8, 10))
    original_logits = model(prompts)
    _, cache = model.run_with_cache(prompts)

    neutral = cache[act_name][:, -1, :]
    positive = last_token_activations(
        model, act_name, torch.randint(0, model.cfg.d_vocab, (8, 12))
    )
    negative = last_token_activations(
        model, act_name, torch.randint(0, model.cfg.d_vocab, (8, 12))
    )
    editor = SpectralEditor(variance_ratio=0.9).fit(neutral, positive, negative)

    hooks = spectral_editing_fwd_hooks({1: editor})
    assert [name for name, _ in hooks] == [act_name]

    captured: list[torch.Tensor] = []

    def capture_hook(activations: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        captured.append(activations)
        return activations

    edited_logits = model.run_with_hooks_with_saes(
        prompts, fwd_hooks=hooks + [(act_name, capture_hook)]
    )

    assert isinstance(edited_logits, torch.Tensor)
    assert tuple(captured[0].shape) == tuple(cache[act_name].shape)
    assert_close(captured[0], editor.edit(cache[act_name]))
    assert_not_close(edited_logits, original_logits)


def test_fit_rejects_unpaired_demonstrations():
    with pytest.raises(ValueError):
        SpectralEditor().fit(torch.randn(8, 16), torch.randn(8, 16), torch.randn(6, 16))
    with pytest.raises(ValueError):
        SpectralEditor().fit(
            torch.randn(2, 8, 16), torch.randn(2, 8, 16), torch.randn(2, 8, 16)
        )
