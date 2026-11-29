import copy

import pytest
import torch
from transformer_lens.hook_points import HookPoint

from sae_lens.analysis.reasoning_features import (
    REASONING_VOCABULARY,
    compute_reason_scores,
    expand_reasoning_mask,
    find_reasoning_token_masks,
    make_feature_steering_hook,
    select_reasoning_features,
)
from sae_lens.saes.standard_sae import StandardSAE
from tests.helpers import assert_close, build_sae_cfg, random_params


def test_find_reasoning_token_masks_matches_surface_variants():
    tokens = [
        [
            "<s>",
            "Wait",
            ",",
            " maybe",
            "maybe",
            " But",
            "but",
            " Another",
            "another",
            " Let",
            " me",
            " let",
            "check",
            " hmm",
            "Hmm",
        ]
    ]
    masks = find_reasoning_token_masks(tokens)

    assert set(masks) == set(REASONING_VOCABULARY)
    assert all(mask.shape == (1, 15) for mask in masks.values())
    assert masks["wait"][0, 1]
    assert masks["maybe"][0, 3]
    assert masks["maybe"][0, 4]
    # "but" and "another" only match their capitalized forms
    assert masks["but"][0, 5]
    assert not masks["but"][0, 6]
    assert masks["another"][0, 7]
    assert not masks["another"][0, 8]
    # "let me" matches the phrase, not a lone "let"
    assert masks["let me"][0, 9]
    assert not masks["let me"][0, 11]
    assert masks["hmm"][0, 13]
    assert masks["hmm"][0, 14]
    assert masks["therefore"].sum() == 0
    assert sum(mask.sum().item() for mask in masks.values()) == 8


def test_find_reasoning_token_masks_requires_rectangular_tokens():
    with pytest.raises(ValueError):
        find_reasoning_token_masks([["wait"], ["hmm", "wait"]])


def test_expand_reasoning_mask_dilates_asymmetrically():
    mask = torch.zeros(2, 10, dtype=torch.bool)
    mask[0, 5] = True
    mask[1, 0] = True

    expanded = expand_reasoning_mask(mask)

    assert expanded[0].tolist() == [False] * 3 + [True] * 6 + [False]
    assert expanded[1].tolist() == [True] * 4 + [False] * 6
    assert torch.equal(expand_reasoning_mask(mask, 0, 0), mask)


def test_compute_reason_scores_matches_hand_computed_values():
    tokens = [["the"] * 24]
    tokens[0][6] = " wait"
    tokens[0][18] = " hmm"
    vocabulary = ["wait", "hmm"]
    wait_window = list(range(4, 10))
    hmm_window = list(range(16, 22))
    reasoning_positions = wait_window + hmm_window
    other_positions = [
        position for position in range(24) if position not in reasoning_positions
    ]
    activations = torch.zeros(1, 24, 4)
    # feature 0 fires only inside reasoning windows, feature 1 only outside,
    # feature 2 everywhere and feature 3 only inside "wait" windows.
    activations[0, reasoning_positions, 0] = 2.0
    activations[0, other_positions, 1] = 1.0
    activations[0, :, 2] = 1.0
    activations[0, wait_window, 3] = 3.0

    scores = compute_reason_scores(activations, tokens, vocabulary=vocabulary)

    assert scores.shape == (4,)
    # feature 0: reasoning mass share 2/4.5 with uniform entropy 1
    # feature 1: no reasoning mass, half of the non-reasoning mass
    # feature 2: 1/4.5 of reasoning mass, half of non-reasoning mass
    # feature 3: all its reasoning mass sits on one word, entropy 0 kills it
    assert scores.tolist() == pytest.approx([4 / 9, -0.5, 2 / 9 - 0.5, 0.0])
    assert torch.argmax(scores).item() == 0


def test_select_reasoning_features_applies_quantile_cutoff():
    scores = torch.arange(1000, dtype=torch.float32)
    selected = select_reasoning_features(scores)
    assert torch.equal(selected, torch.tensor([997, 998, 999]))
    assert torch.equal(
        select_reasoning_features(torch.tensor([0.0, 1.0, 2.0, 3.0]), quantile=0.5),
        torch.tensor([2, 3]),
    )
    # the score exactly at the threshold (2.0 at index 1) is excluded
    assert torch.equal(
        select_reasoning_features(torch.tensor([1.0, 2.0, 3.0]), quantile=0.5),
        torch.tensor([2]),
    )


def test_make_feature_steering_hook_adds_scaled_decoder_direction():
    sae = StandardSAE(build_sae_cfg())
    random_params(sae)
    activations = torch.randn(2, 5, sae.cfg.d_in)

    hook = make_feature_steering_hook(
        sae, 3, feature_max_activation=1.5, steering_strength=2.0
    )
    assert_close(hook(activations, HookPoint()), activations + 3.0 * sae.W_dec[3])

    suppress = make_feature_steering_hook(
        sae, 0, feature_max_activation=2.0, steering_strength=-1.0
    )
    assert_close(suppress(activations, HookPoint()), activations - 2.0 * sae.W_dec[0])


def test_feature_steering_hook_fires_inside_sae_encode():
    sae = StandardSAE(build_sae_cfg())
    random_params(sae)
    clean_sae = copy.deepcopy(sae)
    activations = torch.randn(4, 6, sae.cfg.d_in)

    sae.add_perma_hook(
        "hook_sae_input",
        make_feature_steering_hook(
            sae, 1, feature_max_activation=2.0, steering_strength=1.0
        ),
    )
    steered_acts = sae.encode(activations)
    expected_acts = clean_sae.encode(activations + 2.0 * sae.W_dec[1])

    assert_close(steered_acts, expected_acts)
