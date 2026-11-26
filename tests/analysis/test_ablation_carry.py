"""Tests for measuring whether feature ablations carry across SAE seeds."""

import math

import pytest
import torch
from transformer_lens import HookedTransformerConfig

from sae_lens.analysis.ablation_carry import (
    FeatureMatch,
    ablation_layer_deltas,
    ablation_output_deltas,
    evaluate_carry,
    match_feature_directions,
    measure_ablation_carry,
    shuffled_matches,
)
from sae_lens.analysis.hooked_sae_transformer import HookedSAETransformer
from sae_lens.saes.sae import SAEMetadata
from sae_lens.saes.standard_sae import StandardSAE, StandardSAEConfig
from sae_lens.synthetic.evals import mean_correlation_coefficient
from sae_lens.util import cosine_similarities
from tests.helpers import assert_close

D_MODEL = 32
D_SAE = 96
NUM_SHARED = 24
UNSHARED_SCALE = 0.05
DEAD_FEATURE = 7
HOOK_NAME = "blocks.0.hook_mlp_out"


def make_model() -> HookedSAETransformer:
    """A tiny offline model with a hookable `blocks.0.hook_mlp_out` site."""
    cfg = HookedTransformerConfig(
        d_model=D_MODEL,
        n_layers=2,
        n_heads=4,
        d_head=8,
        d_mlp=64,
        d_vocab=100,
        n_ctx=32,
        act_fn="relu",
    )
    return HookedSAETransformer(cfg)


def make_sae(dtype: str = "float32") -> StandardSAE:
    cfg = StandardSAEConfig(
        d_in=D_MODEL,
        d_sae=D_SAE,
        dtype=dtype,
        device="cpu",
        metadata=SAEMetadata(
            model_name="test-model",
            hook_name=HOOK_NAME,
            hook_head_index=None,
            prepend_bos=False,
        ),
    )
    return StandardSAE(cfg)


def make_seed_pair() -> tuple[StandardSAE, StandardSAE]:
    """Two SAEs agreeing on their first NUM_SHARED features and differing elsewhere.

    Scaling the unshared features down keeps the two reconstructions close, the
    way two SAEs trained on the same data would be, while leaving their feature
    directions genuinely different.
    """
    sae_a = make_sae()
    sae_b = make_sae()
    with torch.no_grad():
        sae_b.W_dec[:NUM_SHARED] = sae_a.W_dec[:NUM_SHARED]
        sae_b.W_enc[:, :NUM_SHARED] = sae_a.W_enc[:, :NUM_SHARED]
        sae_b.b_enc[:NUM_SHARED] = sae_a.b_enc[:NUM_SHARED]
        for sae in (sae_a, sae_b):
            sae.W_dec[NUM_SHARED:] *= UNSHARED_SCALE
            sae.W_enc[:, NUM_SHARED:] *= UNSHARED_SCALE
    return sae_a, sae_b


def make_tokens() -> torch.Tensor:
    return torch.randint(0, 100, (2, 16))


def test_match_feature_directions_recovers_permuted_features():
    directions = torch.randn(40, D_MODEL)
    order = torch.randperm(40)
    permuted = directions[order]

    matches = match_feature_directions(directions, permuted)

    assert [match.index_a for match in matches] == list(range(40))
    for match in matches:
        assert int(order[match.index_b]) == match.index_a
        assert match.similarity == pytest.approx(1.0, abs=1e-5)
    mean_similarity = sum(match.similarity for match in matches) / len(matches)
    assert mean_similarity == pytest.approx(
        mean_correlation_coefficient(directions, permuted)
    )


def test_shuffled_matches_permutes_partners_and_recomputes_similarity():
    directions_a = torch.randn(50, D_MODEL)
    directions_b = torch.randn(50, D_MODEL)
    matches = [
        FeatureMatch(
            index,
            index,
            float(
                cosine_similarities(
                    directions_a[index : index + 1], directions_b[index : index + 1]
                ).abs()
            ),
        )
        for index in range(50)
    ]

    shuffled = shuffled_matches(matches, directions_a, directions_b)

    assert shuffled != matches
    assert [match.index_a for match in shuffled] == list(range(50))
    assert sorted(match.index_b for match in shuffled) == list(range(50))
    for match in shuffled:
        expected = float(
            cosine_similarities(
                directions_a[match.index_a : match.index_a + 1],
                directions_b[match.index_b : match.index_b + 1],
            ).abs()
        )
        assert match.similarity == pytest.approx(expected)


def test_ablation_layer_deltas_remove_single_feature_contributions():
    sae = make_sae(dtype="float64")
    activations = torch.randn(4, 12, D_MODEL)

    indices = [0, 5, D_SAE - 1]
    deltas = ablation_layer_deltas(sae, activations, indices)

    feature_acts = sae.encode(activations)
    for row, index in enumerate(indices):
        contribution = -feature_acts[..., index : index + 1] * sae.W_dec[index]
        assert_close(deltas[row], contribution)

    single_position = torch.randn(1, 1, D_MODEL)
    acts = sae.encode(single_position)
    assert not bool((acts > 0).all())
    dead = int(torch.nonzero((acts <= 0).reshape(-1))[0])
    delta = ablation_layer_deltas(sae, single_position, [dead])[0]
    assert torch.count_nonzero(delta) == 0


def test_ablation_output_deltas_ablate_only_named_features():
    model = make_model()
    sae = make_sae()
    with torch.no_grad():
        sae.W_enc[:, DEAD_FEATURE] = 0.0
        sae.b_enc[DEAD_FEATURE] = -100.0
    tokens = make_tokens()

    logits, cache = model.run_with_cache_with_saes(tokens, saes=[sae])
    feature_acts = cache[f"{HOOK_NAME}.hook_sae_acts_post"]
    active = int(feature_acts.sum(dim=(0, 1)).argmax())

    deltas = ablation_output_deltas(model, sae, tokens, [active, DEAD_FEATURE])

    assert deltas.shape == (2, *logits.shape)
    assert deltas[0].norm() > 0
    assert torch.count_nonzero(deltas[1]) == 0
    assert len(model._acts_to_saes) == 0


def test_evaluate_carry_scores_reproduction_of_the_first_change():
    reference = torch.tensor([[3.0, 0.0, 4.0]])
    matches = [FeatureMatch(index, index, 1.0) for index in range(6)]
    deltas_a = torch.stack([reference] * 4 + [reference, torch.zeros(1, 3)])
    deltas_b = torch.stack(
        [
            reference,
            2.0 * reference,
            -reference,
            torch.tensor([[0.0, 5.0, 0.0]]),
            torch.zeros(1, 3),
            torch.zeros(1, 3),
        ]
    )

    evaluation = evaluate_carry(deltas_a, deltas_b, matches, tolerance=0.5)

    assert [pair.carries for pair in evaluation.pairs] == [
        True,
        False,
        False,
        False,
        False,
        False,
    ]
    assert [pair.evaluated for pair in evaluation.pairs] == [
        True,
        True,
        True,
        True,
        True,
        False,
    ]
    assert evaluation.num_evaluated == 5
    assert evaluation.carry_fraction == pytest.approx(1 / 5)
    assert evaluation.pairs[0].relative_error == pytest.approx(0.0)
    assert evaluation.pairs[0].cosine == pytest.approx(1.0)
    assert evaluation.pairs[1].relative_error == pytest.approx(1.0)
    assert evaluation.pairs[1].cosine == pytest.approx(1.0)
    assert evaluation.pairs[2].relative_error == pytest.approx(2.0)
    assert evaluation.pairs[2].cosine == pytest.approx(-1.0)
    assert evaluation.pairs[3].relative_error == pytest.approx(2**0.5)
    assert evaluation.pairs[3].cosine == pytest.approx(0.0)
    assert evaluation.pairs[4].relative_error == pytest.approx(1.0)
    assert math.isnan(evaluation.pairs[4].cosine)
    assert evaluation.pairs[5].carries is False

    looser = evaluate_carry(deltas_a, deltas_b, matches, tolerance=1.0)
    assert [pair.carries for pair in looser.pairs] == [
        True,
        True,
        False,
        False,
        False,
        False,
    ]


def test_evaluate_carry_excludes_no_op_pairs():
    reference = torch.tensor([[3.0, 0.0, 4.0]])
    negligible = 0.25 * reference
    matches = [FeatureMatch(0, 0, 1.0), FeatureMatch(1, 1, 1.0)]
    deltas = torch.stack([negligible, reference])

    evaluation = evaluate_carry(deltas, deltas, matches, min_delta_norm=2.0)

    assert evaluation.num_evaluated == 1
    assert evaluation.carry_fraction == 1.0
    assert evaluation.pairs[0].evaluated is False
    assert evaluation.pairs[1].evaluated is True


def test_measure_ablation_carry_reports_shared_features_and_controls():
    model = make_model()
    sae_a, sae_b = make_seed_pair()
    tokens = make_tokens()
    shared = list(range(NUM_SHARED))

    carried = measure_ablation_carry(
        model, sae_a, sae_b, tokens, feature_indices=shared
    )

    assert [pair.match.index_b for pair in carried.pairs] == shared
    assert carried.num_evaluated > 0
    assert carried.carry_fraction == 1.0
    for pair in carried.pairs:
        if pair.evaluated:
            assert pair.match.similarity == pytest.approx(1.0, abs=1e-5)
            assert pair.cosine == pytest.approx(1.0, abs=1e-3)
            assert pair.relative_error < 0.05

    shuffled = measure_ablation_carry(
        model, sae_a, sae_b, tokens, feature_indices=shared, shuffle_matches=True
    )
    assert shuffled.carry_fraction < 0.25
    assert shuffled.carry_fraction < carried.carry_fraction

    random_directions = measure_ablation_carry(
        model, sae_a, make_sae(), tokens, feature_indices=shared
    )
    assert random_directions.carry_fraction < 0.25


def test_layer_screen_agrees_with_output_for_shared_features():
    model = make_model()
    sae_a, sae_b = make_seed_pair()
    tokens = make_tokens()
    shared = list(range(NUM_SHARED))

    carried = measure_ablation_carry(
        model, sae_a, sae_b, tokens, feature_indices=shared
    )
    _, cache = model.run_with_cache_with_saes(tokens, saes=[sae_a])
    site_activations = cache[f"{HOOK_NAME}.hook_sae_input"]

    screened = evaluate_carry(
        ablation_layer_deltas(sae_a, site_activations, shared),
        ablation_layer_deltas(sae_b, site_activations, shared),
        [pair.match for pair in carried.pairs],
    )

    assert screened.num_evaluated == carried.num_evaluated
    assert screened.carry_fraction == 1.0
