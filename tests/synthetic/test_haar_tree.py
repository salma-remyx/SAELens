from typing import Any

import pytest
import torch

from sae_lens.registry import get_sae_training_class
from sae_lens.saes.sae import TrainStepInput
from sae_lens.saes.topk_sae import TopKTrainingSAE, TopKTrainingSAEConfig
from sae_lens.synthetic.activation_generator import ActivationGenerator
from sae_lens.synthetic.evals import eval_sae_on_synthetic_data
from sae_lens.synthetic.feature_dictionary import FeatureDictionary
from sae_lens.synthetic.haar_tree import (
    HaarTopKTrainingSAE,
    HaarTopKTrainingSAEConfig,
    ground_truth_sibling_pairs,
    haar_loss_weight,
    haar_proximity_loss,
    match_features_to_latents,
    random_baseline_distance,
    sibling_pair_indices,
    tree_distances,
    tree_locality_metrics,
)
from sae_lens.synthetic.hierarchy import HierarchyConfig, generate_hierarchy
from sae_lens.synthetic.training import train_toy_sae
from tests.helpers import build_topk_runner_cfg

HIDDEN_DIM = 32
NUM_FEATURES = 32
K = 6
TRAINING_STEPS = 600
BATCH_SIZE = 128
HAAR_COEFFICIENT = 4.0
HAAR_ANNEAL_STEPS = TRAINING_STEPS // 2
NUM_REPEATS = 5


def _sibling_cosine_loss(acts: torch.Tensor, pairs: list[list[int]]) -> float:
    similarities = [
        torch.nn.functional.cosine_similarity(
            acts[:, left], acts[:, right], dim=0
        ).item()
        for left, right in pairs
    ]
    return 1 - sum(similarities) / len(similarities)


def _topk_training_cfg() -> TopKTrainingSAEConfig:
    cfg = build_topk_runner_cfg(
        d_in=HIDDEN_DIM,
        d_sae=NUM_FEATURES,
        k=K,
        dtype="float32",
        device="cpu",
    ).sae
    assert isinstance(cfg, TopKTrainingSAEConfig)
    return cfg


def _haar_training_cfg(**kwargs: Any) -> HaarTopKTrainingSAEConfig:
    haar_kwargs: dict[str, Any] = {
        "haar_loss_coefficient": HAAR_COEFFICIENT,
        "haar_anneal_steps": HAAR_ANNEAL_STEPS,
    }
    haar_kwargs.update(kwargs)
    base = _topk_training_cfg().__dict__
    return HaarTopKTrainingSAEConfig(**base, **haar_kwargs)


def test_sibling_pair_indices_pairs_consecutive_atoms():
    assert sibling_pair_indices(8).tolist() == [
        [0, 1],
        [2, 3],
        [4, 5],
        [6, 7],
    ]


def test_sibling_pair_indices_leaves_odd_atom_unpaired():
    assert sibling_pair_indices(5).tolist() == [[0, 1], [2, 3]]


def test_haar_proximity_loss_is_zero_when_all_siblings_share_profiles():
    acts = torch.rand(64, 8)
    acts[:, 1] = acts[:, 0]
    acts[:, 3] = acts[:, 2]
    acts[:, 5] = acts[:, 4]
    acts[:, 7] = acts[:, 6]

    assert haar_proximity_loss(acts).item() == pytest.approx(0.0, abs=1e-6)


def test_haar_proximity_loss_equals_one_minus_cosine_between_siblings():
    acts = torch.rand(512, 8) * (torch.rand(512, 8) < 0.3)

    loss = haar_proximity_loss(acts).item()

    assert loss == pytest.approx(
        _sibling_cosine_loss(acts, sibling_pair_indices(8).tolist()), abs=1e-5
    )


def test_haar_proximity_loss_depends_only_on_sibling_pairs():
    acts = torch.rand(512, 8)
    # pairs are preserved but sit at different positions in the tree
    reordered = acts[:, [2, 3, 0, 1, 6, 7, 4, 5]]

    assert haar_proximity_loss(acts).item() == pytest.approx(
        haar_proximity_loss(reordered).item(), abs=1e-6
    )


def test_haar_proximity_loss_skips_pairs_with_a_dead_atom():
    acts = torch.rand(512, 4)
    # atom 1 never fires, so the pair (0, 1) is dropped from the mean
    acts[:, 1] = 0.0

    loss = haar_proximity_loss(acts).item()

    cosine = torch.nn.functional.cosine_similarity(acts[:, 2], acts[:, 3], dim=0)
    assert loss == pytest.approx(1 - cosine.item(), abs=1e-5)


def test_haar_proximity_loss_is_zero_when_every_atom_is_dead():
    assert haar_proximity_loss(torch.zeros(32, 8)).item() == pytest.approx(0.0)


def test_haar_proximity_loss_supports_custom_sibling_pairs():
    acts = torch.rand(512, 4)
    pairs = torch.tensor([[0, 3], [1, 2]])

    loss = haar_proximity_loss(acts, pairs).item()

    assert loss == pytest.approx(_sibling_cosine_loss(acts, pairs.tolist()), abs=1e-5)


def test_haar_proximity_loss_falls_when_siblings_co_fire():
    shared = (torch.rand(4096, 1) < 0.3).float()
    co_firing = shared.repeat(1, 8) * torch.rand(4096, 8)
    independent = (torch.rand(4096, 8) < 0.3).float() * torch.rand(4096, 8)

    assert haar_proximity_loss(co_firing).item() < haar_proximity_loss(
        independent
    ).item()


def test_haar_loss_weight_decays_linearly_to_exactly_zero():
    assert haar_loss_weight(0, 4.0, 100) == pytest.approx(4.0)
    assert haar_loss_weight(25, 4.0, 100) == pytest.approx(3.0)
    assert haar_loss_weight(99, 4.0, 100) == pytest.approx(0.04)
    assert haar_loss_weight(100, 4.0, 100) == 0.0
    assert haar_loss_weight(10_000, 4.0, 100) == 0.0


def test_haar_loss_weight_is_constant_without_annealing():
    assert haar_loss_weight(0, 2.5, None) == pytest.approx(2.5)
    assert haar_loss_weight(10_000, 2.5, None) == pytest.approx(2.5)


def test_tree_distances_use_leaf_index_order():
    distances = tree_distances(8)

    assert distances[0, 0].item() == 0
    assert distances[3, 2].item() == 2
    assert distances[0, 3].item() == 4
    assert distances[4, 7].item() == 4
    assert distances[0, 4].item() == 6
    assert distances[1, 6].item() == 6
    assert bool((distances == distances.T).all())


def test_random_baseline_distance_is_the_mean_over_all_leaf_pairs():
    d_sae = 64
    distances = tree_distances(d_sae)
    # a matched sibling pair lands on a random ordered pair of distinct leaves
    ordered_mean = distances.double().flatten().sum().item() / (d_sae * (d_sae - 1))

    assert ordered_mean == pytest.approx(random_baseline_distance(d_sae))


def test_ground_truth_sibling_pairs_reads_hierarchy():
    hierarchy = generate_hierarchy(
        8,
        HierarchyConfig(total_root_nodes=2, branching_factor=2, max_depth=2),
        seed=0,
    )

    assert sorted(ground_truth_sibling_pairs(hierarchy)) == [
        (2, 3),
        (4, 5),
        (6, 7),
    ]


def test_match_features_to_latents_recovers_permuted_decoder():
    feature_dict = FeatureDictionary(num_features=NUM_FEATURES, hidden_dim=HIDDEN_DIM)
    permutation = torch.randperm(NUM_FEATURES)

    assignment = match_features_to_latents(
        feature_dict.feature_vectors[permutation],
        feature_dict.feature_vectors,
    )

    # latent i holds feature permutation[i], so that feature is the match
    assert assignment[permutation].tolist() == list(range(NUM_FEATURES))


def test_tree_locality_metrics_scores_a_perfect_dictionary_at_one():
    feature_dict = FeatureDictionary(num_features=NUM_FEATURES, hidden_dim=HIDDEN_DIM)
    sibling_pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]

    metrics = tree_locality_metrics(
        feature_dict.feature_vectors,
        feature_dict.feature_vectors,
        sibling_pairs,
    )

    # every ground-truth sibling pair already sits on sibling latents
    assert metrics.mean_sibling_distance == pytest.approx(2.0)
    assert metrics.sibling_adjacent_fraction == pytest.approx(1.0)
    assert metrics.locality_score == pytest.approx(1.0)
    assert metrics.num_sibling_pairs == 4


def test_tree_locality_metrics_scores_scrambled_dictionary_below_one():
    feature_dict = FeatureDictionary(num_features=NUM_FEATURES, hidden_dim=HIDDEN_DIM)
    scrambled = feature_dict.feature_vectors[
        [15, 0, 13, 2, 3, 12, 1, 4, 8, 7, 10, 6, 9, 11, 5, 14]
    ]

    metrics = tree_locality_metrics(
        scrambled,
        feature_dict.feature_vectors,
        [(0, 1), (2, 3), (4, 5), (6, 7)],
    )

    assert metrics.mean_sibling_distance > 2.0
    assert metrics.sibling_adjacent_fraction < 1.0
    assert metrics.locality_score < 0.5


def test_tree_locality_metrics_raises_without_matchable_sibling_pairs():
    feature_dict = FeatureDictionary(num_features=NUM_FEATURES, hidden_dim=HIDDEN_DIM)

    with pytest.raises(ValueError, match="no ground-truth sibling pair"):
        tree_locality_metrics(
            feature_dict.feature_vectors,
            feature_dict.feature_vectors,
            [],
        )


def test_haar_topk_training_class_is_registered():
    training_class, config_class = get_sae_training_class("haar_topk")

    assert training_class is HaarTopKTrainingSAE
    assert config_class is HaarTopKTrainingSAEConfig


def _train_step_input(sae_in: torch.Tensor, n_training_steps: int) -> TrainStepInput:
    return TrainStepInput(
        sae_in=sae_in,
        coefficients={},
        dead_neuron_mask=None,
        n_training_steps=n_training_steps,
        is_logging_step=False,
    )


def test_haar_topk_training_sae_adds_annealed_proximity_loss():
    sae = HaarTopKTrainingSAE(_haar_training_cfg())
    sae_in = torch.randn(16, HIDDEN_DIM)

    early = sae.training_forward_pass(_train_step_input(sae_in, 0)).losses
    late = sae.training_forward_pass(_train_step_input(sae_in, TRAINING_STEPS)).losses

    assert "haar_proximity_loss" in early
    assert early["haar_proximity_loss"].item() > 0.0
    # past the anneal horizon the objective is plain reconstruction again
    assert late["haar_proximity_loss"].item() == pytest.approx(0.0)
    assert "auxiliary_reconstruction_loss" in late


def test_haar_topk_training_sae_matches_plain_topk_after_annealing_completes():
    haar_sae = HaarTopKTrainingSAE(_haar_training_cfg())
    topk_sae = TopKTrainingSAE(_topk_training_cfg())
    topk_sae.load_state_dict(haar_sae.state_dict())

    sae_in = torch.randn(16, HIDDEN_DIM)
    step_input = _train_step_input(sae_in, 10 * TRAINING_STEPS)

    haar_losses = haar_sae.training_forward_pass(step_input).losses
    topk_losses = topk_sae.training_forward_pass(step_input).losses

    assert haar_losses["mse_loss"].item() == pytest.approx(
        topk_losses["mse_loss"].item()
    )
    assert set(topk_losses).issubset(haar_losses)


def _hierarchical_setup() -> tuple[
    FeatureDictionary, ActivationGenerator, list[tuple[int, int]]
]:
    hierarchy = generate_hierarchy(
        NUM_FEATURES,
        HierarchyConfig(
            total_root_nodes=2,
            branching_factor=2,
            max_depth=3,
            compensate_probabilities=True,
        ),
    )
    feature_dict = FeatureDictionary(num_features=NUM_FEATURES, hidden_dim=HIDDEN_DIM)
    activations_gen = ActivationGenerator(
        num_features=NUM_FEATURES,
        firing_probabilities=0.5,
        modify_activations=hierarchy.modifier,
    )
    return feature_dict, activations_gen, ground_truth_sibling_pairs(hierarchy)


def _sibling_proximity(
    sae: TopKTrainingSAE,
    feature_dict: FeatureDictionary,
    activations_gen: ActivationGenerator,
) -> float:
    feature_dict.eval()
    return haar_proximity_loss(
        sae.encode(feature_dict(activations_gen.sample(4096)))
    ).item()


def _train_on_hierarchical_data(sae: TopKTrainingSAE) -> tuple[float, float]:
    feature_dict, activations_gen, sibling_pairs = _hierarchical_setup()
    train_toy_sae(
        sae=sae,
        feature_dict=feature_dict,
        activations_generator=activations_gen,
        training_samples=TRAINING_STEPS * BATCH_SIZE,
        batch_size=BATCH_SIZE,
        lr=1e-2,
    )
    locality = tree_locality_metrics(
        sae.W_dec.detach(),
        feature_dict.feature_vectors,
        sibling_pairs,
    ).locality_score
    explained_variance = eval_sae_on_synthetic_data(
        sae, feature_dict, activations_gen, num_samples=2048
    ).explained_variance
    return locality, explained_variance


def test_train_toy_sae_with_haar_loss_pulls_siblings_together():
    feature_dict, activations_gen, _ = _hierarchical_setup()
    untrained = _sibling_proximity(
        HaarTopKTrainingSAE(_haar_training_cfg()), feature_dict, activations_gen
    )
    sae = HaarTopKTrainingSAE(_haar_training_cfg())
    train_toy_sae(
        sae=sae,
        feature_dict=feature_dict,
        activations_generator=activations_gen,
        training_samples=HAAR_ANNEAL_STEPS * BATCH_SIZE,
        batch_size=BATCH_SIZE,
        lr=1e-2,
    )

    assert _sibling_proximity(sae, feature_dict, activations_gen) < untrained


def test_haar_topk_sae_recovers_more_tree_locality_than_plain_topk():
    scores = {}
    explained_variances = []
    for _ in range(NUM_REPEATS):
        for architecture, sae in (
            ("topk", TopKTrainingSAE(_topk_training_cfg())),
            ("haar_topk", HaarTopKTrainingSAE(_haar_training_cfg())),
        ):
            locality, explained_variance = _train_on_hierarchical_data(sae)
            scores.setdefault(architecture, []).append(locality)
            if architecture == "haar_topk":
                explained_variances.append(explained_variance)

    # the regulariser is reverse-annealed to zero, so the reconstruction the
    # haar SAE reaches must still be usable
    assert min(explained_variances) > 0.7
    haar_mean = sum(scores["haar_topk"]) / NUM_REPEATS
    topk_mean = sum(scores["topk"]) / NUM_REPEATS
    assert haar_mean > topk_mean
