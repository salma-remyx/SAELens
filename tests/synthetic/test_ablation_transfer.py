import math

import pytest
import torch

from sae_lens.saes.standard_sae import StandardTrainingSAE, StandardTrainingSAEConfig
from sae_lens.saes.topk_sae import TopKTrainingSAE, TopKTrainingSAEConfig
from sae_lens.synthetic.ablation_transfer import (
    ablation_effects,
    eval_ablation_carry_on_synthetic_data,
    match_features_by_direction,
    measure_ablation_carry,
    screening_auroc,
)
from sae_lens.synthetic.activation_generator import ActivationGenerator
from sae_lens.synthetic.feature_dictionary import FeatureDictionary
from sae_lens.synthetic.initialization import init_sae_to_match_feature_dict
from sae_lens.synthetic.training import train_toy_sae
from tests.helpers import assert_close, random_params


def _build_sae(
    num_features: int,
    hidden_dim: int,
    dtype: str = "float32",
) -> StandardTrainingSAE:
    cfg = StandardTrainingSAEConfig(
        d_in=hidden_dim,
        d_sae=num_features,
        apply_b_dec_to_input=False,
        dtype=dtype,
    )
    return StandardTrainingSAE(cfg)


def _permuted_pair(
    num_features: int,
    permutation: torch.Tensor,
) -> tuple[StandardTrainingSAE, StandardTrainingSAE, FeatureDictionary]:
    """Two SAEs that learned the same features in a different order."""
    feature_dict = FeatureDictionary(
        num_features=num_features, hidden_dim=num_features
    )

    sae_a = _build_sae(num_features, num_features)
    sae_b = _build_sae(num_features, num_features)
    init_sae_to_match_feature_dict(sae_a, feature_dict)
    init_sae_to_match_feature_dict(sae_b, feature_dict, feature_ordering=permutation)

    return sae_a, sae_b, feature_dict


class TestAblationEffects:
    def test_removing_a_feature_subtracts_only_its_own_contribution(self) -> None:
        num_features = 8
        hidden_dim = 6
        feature_dict = FeatureDictionary(
            num_features=num_features, hidden_dim=hidden_dim
        )
        sae = _build_sae(num_features, hidden_dim, dtype="float64")
        random_params(sae)

        hidden_acts = feature_dict(torch.rand(128, num_features))
        latents = sae.encode(hidden_acts)
        effects = ablation_effects(sae, hidden_acts)

        expected = torch.stack(
            [
                -(latents[:, i : i + 1] @ sae.W_dec[i : i + 1])
                for i in range(num_features)
            ]
        )
        assert effects.shape == (num_features, 128, hidden_dim)
        assert effects.abs().sum() > 0
        assert_close(effects, expected)

    def test_features_that_never_fire_have_no_effect(self) -> None:
        num_features = 8
        hidden_dim = 6
        feature_dict = FeatureDictionary(
            num_features=num_features, hidden_dim=hidden_dim
        )
        sae = _build_sae(num_features, hidden_dim)
        random_params(sae)

        hidden_acts = feature_dict(torch.rand(64, num_features))
        effects = ablation_effects(sae, hidden_acts)

        dead = (sae.encode(hidden_acts) == 0).all(dim=0)
        assert dead.any()
        assert torch.all(effects[dead] == 0)


class TestMatchFeaturesByDirection:
    def test_recovers_a_permutation_of_the_features(self) -> None:
        num_features = 16
        permutation = torch.randperm(num_features)
        sae_a, sae_b, feature_dict = _permuted_pair(num_features, permutation)

        features_a, features_b = match_features_by_direction(sae_a.W_dec, sae_b.W_dec)

        assert torch.equal(features_a, torch.arange(num_features))
        assert torch.equal(features_b, torch.argsort(permutation))


class TestScreeningAuroc:
    def test_counts_wins_and_half_counts_ties(self) -> None:
        scores = torch.tensor([0.1, 0.2, 0.3, 0.4])
        labels = torch.tensor([False, True, False, True])

        # positives 0.2 and 0.4 beat 3 of the 4 negatives in total
        assert screening_auroc(scores, labels) == pytest.approx(0.75)

    def test_all_ties_scores_half(self) -> None:
        scores = torch.tensor([1.0, 1.0, 1.0])
        labels = torch.tensor([True, False, True])
        assert screening_auroc(scores, labels) == pytest.approx(0.5)

    def test_perfect_separation_scores_one(self) -> None:
        scores = torch.tensor([0.9, 0.8, 0.2, 0.1])
        labels = torch.tensor([True, True, False, False])
        assert screening_auroc(scores, labels) == pytest.approx(1.0)

    def test_single_class_returns_nan(self) -> None:
        scores = torch.tensor([0.9, 0.1])
        labels = torch.tensor([True, True])
        assert math.isnan(screening_auroc(scores, labels))


class TestCarryBetweenPermutedCopies:
    def test_removals_carry_when_the_saes_share_the_same_features(self) -> None:
        num_features = 16
        permutation = torch.randperm(num_features)
        sae_a, sae_b, feature_dict = _permuted_pair(num_features, permutation)
        activations_gen = ActivationGenerator(
            num_features=num_features, firing_probabilities=0.25
        )

        result = eval_ablation_carry_on_synthetic_data(
            sae_a,
            sae_b,
            feature_dict,
            activations_gen,
            num_samples=2000,
        )

        assert result.num_scored == num_features
        assert result.num_negligible == 0
        assert result.carry_rate == pytest.approx(1.0)
        matched_similarity = result.output_similarity[
            result.matches_a, result.matches_b
        ]
        assert matched_similarity.min() == pytest.approx(1.0, abs=1e-5)
        assert result.to_log_dict()["carry_rate"] == pytest.approx(1.0)

    def test_shuffled_matches_do_not_carry(self) -> None:
        num_features = 32
        permutation = torch.randperm(num_features)
        sae_a, sae_b, feature_dict = _permuted_pair(num_features, permutation)
        activations_gen = ActivationGenerator(
            num_features=num_features, firing_probabilities=0.25
        )

        result = eval_ablation_carry_on_synthetic_data(
            sae_a,
            sae_b,
            feature_dict,
            activations_gen,
            num_samples=2000,
        )

        assert result.carry_rate == pytest.approx(1.0)
        assert result.shuffled_control_carry_rate(num_permutations=200) < 0.1


class TestRandomDirectionControl:
    def test_an_sae_whose_directions_stay_random_does_not_carry(self) -> None:
        num_features = 32
        feature_dict = FeatureDictionary(
            num_features=num_features, hidden_dim=num_features
        )
        random_directions = FeatureDictionary(
            num_features=num_features, hidden_dim=num_features, initializer=None
        )
        activations_gen = ActivationGenerator(
            num_features=num_features, firing_probabilities=0.25
        )

        sae_a = _build_sae(num_features, num_features)
        sae_b = _build_sae(num_features, num_features)
        init_sae_to_match_feature_dict(sae_a, feature_dict)
        init_sae_to_match_feature_dict(sae_b, random_directions)

        result = eval_ablation_carry_on_synthetic_data(
            sae_a,
            sae_b,
            feature_dict,
            activations_gen,
            num_samples=2000,
        )

        assert result.num_scored == num_features
        assert result.carry_rate < 0.05


class TestContributionScreen:
    def test_contributions_predict_carries_that_directions_cannot(self) -> None:
        num_features = 16
        feature_dict = FeatureDictionary(
            num_features=num_features, hidden_dim=num_features
        )
        activations_gen = ActivationGenerator(
            num_features=num_features, firing_probabilities=0.25
        )

        # Both SAEs share decoder directions, so direction matching pairs every
        # feature with itself and direction similarity is the same for every
        # pair. SAE B's encoder is a partial permutation, so half of its latents
        # fire on a different feature than their direction suggests.
        permutation = torch.arange(num_features)
        permutation[0:8] = torch.tensor([1, 0, 3, 2, 5, 4, 7, 6])

        sae_a = _build_sae(num_features, num_features)
        sae_b = _build_sae(num_features, num_features)
        init_sae_to_match_feature_dict(sae_a, feature_dict)
        with torch.no_grad():
            sae_b.W_enc.data = feature_dict.feature_vectors[permutation].T.clone()
            sae_b.W_dec.data = feature_dict.feature_vectors.clone()

        result = eval_ablation_carry_on_synthetic_data(
            sae_a,
            sae_b,
            feature_dict,
            activations_gen,
            num_samples=4000,
        )

        assert torch.equal(result.matches_a, torch.arange(num_features))
        assert torch.equal(result.matches_b, torch.arange(num_features))
        assert result.carry_rate == pytest.approx(0.5)
        # Direction similarity is uninformative here, while the layer-level
        # contribution similarity separates the carrying pairs perfectly.
        assert result.direction_auroc < 0.7
        assert result.contribution_auroc > 0.9


class TestMeasureAblationCarry:
    def test_matched_pairs_of_identical_saes_have_unit_effect_ratio(self) -> None:
        num_features = 16
        permutation = torch.randperm(num_features)
        sae_a, sae_b, feature_dict = _permuted_pair(num_features, permutation)
        activations_gen = ActivationGenerator(
            num_features=num_features, firing_probabilities=0.25
        )
        hidden_acts = feature_dict(activations_gen.sample(1000))

        result = measure_ablation_carry(sae_a, sae_b, hidden_acts)

        assert result.output_similarity.shape == (num_features, num_features)
        matched_ratio = result.magnitude_ratio[result.matches_a, result.matches_b]
        assert matched_ratio.min() == pytest.approx(1.0, abs=1e-5)
        assert result.carry_rate == pytest.approx(1.0)

    def test_is_symmetric_in_its_two_saes(self) -> None:
        num_features = 16
        hidden_dim = 12
        feature_dict = FeatureDictionary(
            num_features=num_features, hidden_dim=hidden_dim
        )
        activations_gen = ActivationGenerator(
            num_features=num_features, firing_probabilities=0.25
        )

        saes = []
        for _ in range(2):
            cfg = TopKTrainingSAEConfig(
                d_in=hidden_dim,
                d_sae=num_features,
                k=4,
                apply_b_dec_to_input=False,
            )
            sae = TopKTrainingSAE(cfg)
            train_toy_sae(
                sae,
                feature_dict,
                activations_gen,
                training_samples=200_000,
                batch_size=1024,
                lr=1e-3,
            )
            saes.append(sae)

        hidden_acts = feature_dict(activations_gen.sample(1000))
        forward = measure_ablation_carry(saes[0], saes[1], hidden_acts)
        backward = measure_ablation_carry(saes[1], saes[0], hidden_acts)

        assert forward.num_scored == backward.num_scored
        assert forward.num_scored + forward.num_negligible == num_features
        assert forward.carry_rate == pytest.approx(backward.carry_rate)
        assert_close(forward.output_similarity, backward.output_similarity.T)
        assert_close(
            forward.contribution_similarity, backward.contribution_similarity.T
        )

        # Only pairs with a measurable effect on both sides have a meaningful
        # ratio; the reciprocal relation must hold for exactly those pairs.
        scored = (
            forward.effect_norm_a[:, None] >= forward.min_effect_norm
        ) & (forward.effect_norm_b[None, :] >= forward.min_effect_norm)
        assert int(scored[forward.matches_a, forward.matches_b].sum()) == (
            forward.num_scored
        )
        assert_close(
            forward.magnitude_ratio[scored],
            1.0 / backward.magnitude_ratio.T[scored],
        )
