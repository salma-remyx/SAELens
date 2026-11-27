import pytest
import torch

from sae_lens.analysis import (
    AblationCarryResult,
    FeatureMatches,
    match_sae_features,
    measure_ablation_carry,
)
from sae_lens.analysis.hooked_sae_transformer import HookedSAETransformer
from sae_lens.saes.sae import SAEMetadata
from sae_lens.saes.standard_sae import StandardSAE, StandardSAEConfig
from tests.helpers import TINYSTORIES_MODEL, assert_close, random_params

MODEL = TINYSTORIES_MODEL
PROMPT = "Hello World!"
HOOK_NAME = "blocks.0.hook_mlp_out"
D_SAE = 32


@pytest.fixture(scope="module")
def model():
    model = HookedSAETransformer.from_pretrained(MODEL, device="cpu")
    yield model
    model.reset_saes()  # type: ignore


def make_random_sae(d_sae: int, d_in: int, hook_name: str = HOOK_NAME) -> StandardSAE:
    cfg = StandardSAEConfig(
        d_in=d_in,
        d_sae=d_sae,
        dtype="float32",
        device="cpu",
        metadata=SAEMetadata(
            model_name=MODEL,
            hook_name=hook_name,
            hook_head_index=None,
            prepend_bos=True,
        ),
    )
    sae = StandardSAE(cfg)
    random_params(sae)
    # random_params fills weights with positive values only, which would make
    # distinct features write in near-identical directions; redraw the
    # encoder and decoder with mixed signs for non-degenerate feature geometry.
    with torch.no_grad():
        sae.W_enc.copy_(torch.randn_like(sae.W_enc))
        sae.W_dec.copy_(torch.randn_like(sae.W_dec))
    return sae


def test_match_sae_features_recovers_permuted_decoder_rows():
    sae_a = make_random_sae(d_sae=12, d_in=16)
    sae_b = make_random_sae(d_sae=12, d_in=16)
    perm = torch.randperm(12)
    with torch.no_grad():
        sae_b.W_dec.copy_(sae_a.W_dec[perm])

    matches = match_sae_features(sae_a, sae_b)

    assert isinstance(matches, FeatureMatches)
    assert_close(matches.feature_a, torch.arange(12))
    assert_close(sae_a.W_dec[matches.feature_a], sae_b.W_dec[matches.feature_b])
    assert_close(matches.direction_cosine, torch.ones(12), atol=1e-5, rtol=1e-5)


def test_identical_saes_carry_every_scored_pair(model: HookedSAETransformer):
    sae_a = make_random_sae(d_sae=D_SAE, d_in=model.cfg.d_model)
    sae_b = make_random_sae(d_sae=D_SAE, d_in=model.cfg.d_model)
    sae_b.load_state_dict(sae_a.state_dict())

    result = measure_ablation_carry(model, sae_a, sae_b, PROMPT, tolerance=0.9)

    assert isinstance(result, AblationCarryResult)
    assert_close(result.feature_b, result.feature_a)
    scored = ~result.no_effect
    assert int(scored.sum()) > 0
    assert_close(
        result.carry_cosine[scored],
        torch.ones(int(scored.sum())),
        atol=1e-5,
        rtol=1e-5,
    )
    assert bool(result.carried[scored].all())
    assert result.carry_fraction == pytest.approx(1.0)


def test_shuffled_matches_do_not_carry(model: HookedSAETransformer):
    sae_a = make_random_sae(d_sae=D_SAE, d_in=model.cfg.d_model)
    sae_b = make_random_sae(d_sae=D_SAE, d_in=model.cfg.d_model)
    sae_b.load_state_dict(sae_a.state_dict())
    matches = match_sae_features(sae_a, sae_b)

    # A cyclic shift pairs every feature with a different one, as in the
    # paper's control that shuffles matches among trained features.
    shift = int(torch.randint(1, D_SAE, (1,)).item())
    shifted = FeatureMatches(
        feature_a=matches.feature_a,
        feature_b=matches.feature_b[(torch.arange(D_SAE) + shift) % D_SAE],
        direction_cosine=matches.direction_cosine,
    )

    result = measure_ablation_carry(
        model, sae_a, sae_b, PROMPT, matches=shifted, tolerance=0.9
    )

    assert result.carry_fraction == pytest.approx(0.0)


def test_inactive_pair_is_flagged_and_excluded(model: HookedSAETransformer):
    sae_a = make_random_sae(d_sae=D_SAE, d_in=model.cfg.d_model)
    sae_b = make_random_sae(d_sae=D_SAE, d_in=model.cfg.d_model)
    sae_b.load_state_dict(sae_a.state_dict())
    with torch.no_grad():
        sae_a.b_enc[0] = -1e6
        sae_b.b_enc[0] = -1e6

    result = measure_ablation_carry(model, sae_a, sae_b, PROMPT, tolerance=0.9)

    assert bool(result.no_effect[0])
    assert int((~result.no_effect).sum()) > 1
    assert result.carry_fraction == pytest.approx(1.0)


def test_measure_ablation_carry_requires_same_activation_site(
    model: HookedSAETransformer,
):
    sae_a = make_random_sae(d_sae=D_SAE, d_in=model.cfg.d_model)
    sae_b = make_random_sae(
        d_sae=D_SAE, d_in=model.cfg.d_model, hook_name="blocks.1.hook_mlp_out"
    )

    with pytest.raises(ValueError, match="same activation site"):
        measure_ablation_carry(model, sae_a, sae_b, PROMPT)
