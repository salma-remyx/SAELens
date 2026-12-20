"""Tests for monotone token detectors as executable SAE feature annotations."""

import numpy as np
import pytest
import torch

import sae_lens.analysis as analysis
from sae_lens.analysis import DetectorScores, MonotoneTokenDetector
from sae_lens.saes.standard_sae import StandardSAE
from tests.helpers import build_sae_cfg

VOCAB_SIZE = 16
MARKER_A = 2
MARKER_B = 3
MARKER_RATE = 0.05
BATCH = 64
SEQ_LEN = 1024
FEATURE = 5


def _planted_rule_stream(
    rng: np.random.Generator, batch: int, seq_len: int
) -> tuple[np.ndarray, np.ndarray]:
    tokens = rng.integers(4, VOCAB_SIZE, size=(batch, seq_len))
    tokens[rng.random(tokens.shape) < MARKER_RATE] = MARKER_A
    tokens[rng.random(tokens.shape) < MARKER_RATE] = MARKER_B
    firing = np.zeros(tokens.shape, dtype=bool)
    firing[:, :-2] |= tokens[:, :-2] == MARKER_A
    firing[:, :-2] |= tokens[:, 2:] == MARKER_B
    return tokens, firing


def test_detector_recovers_planted_token_rule_on_held_out_stream():
    rng = np.random.default_rng()
    tokens, firing = _planted_rule_stream(rng, BATCH, SEQ_LEN)
    detector = MonotoneTokenDetector().fit(tokens, firing)
    assert {(lit.offset, lit.token_id) for lit in detector.literals} == {
        (0, MARKER_A),
        (2, MARKER_B),
    }
    heldout_tokens, heldout_firing = _planted_rule_stream(rng, BATCH, SEQ_LEN)
    scores = detector.score(heldout_tokens, heldout_firing)
    assert scores.f1 == pytest.approx(1.0)
    assert scores.precision == pytest.approx(1.0)
    assert scores.recall == pytest.approx(1.0)
    assert scores.prevalence == pytest.approx(0.095, abs=0.01)


def test_detector_tracks_feature_under_firing_dropout():
    rng = np.random.default_rng()
    tokens, firing = _planted_rule_stream(rng, BATCH, SEQ_LEN)
    dropout = rng.random(firing.shape) < 0.2
    detector = MonotoneTokenDetector().fit(tokens, firing & ~dropout)
    heldout_tokens, heldout_firing = _planted_rule_stream(rng, BATCH, SEQ_LEN)
    heldout_dropout = rng.random(heldout_firing.shape) < 0.2
    scores = detector.score(heldout_tokens, heldout_firing & ~heldout_dropout)
    # A perfect rule detector against 20% one-sided firing dropout has
    # precision 0.8 and recall 1.0, i.e. F1 = 2 * 0.8 / 1.8.
    assert scores.f1 == pytest.approx(2 * 0.8 / 1.8, abs=0.03)


def test_detector_scores_near_zero_when_firing_is_independent_of_tokens():
    rng = np.random.default_rng()
    tokens = rng.integers(0, VOCAB_SIZE, size=(BATCH, SEQ_LEN))
    firing = rng.random((BATCH, SEQ_LEN)) < 0.02
    detector = MonotoneTokenDetector().fit(tokens, firing)
    heldout_tokens = rng.integers(0, VOCAB_SIZE, size=(BATCH, SEQ_LEN))
    heldout_firing = rng.random((BATCH, SEQ_LEN)) < 0.02
    scores = detector.score(heldout_tokens, heldout_firing)
    assert scores.f1 < 0.05


def test_detector_annotates_feature_fired_from_sae_encoded_activations():
    cfg = build_sae_cfg(d_in=VOCAB_SIZE, d_sae=32)
    sae = StandardSAE(cfg)
    sae.initialize_weights()
    with torch.no_grad():
        sae.W_enc[:, FEATURE] = 0.0
        sae.W_enc[MARKER_A, FEATURE] = 4.0
        sae.b_enc[FEATURE] = -1.0
    rng = np.random.default_rng()

    def encode_firing(tokens: np.ndarray) -> np.ndarray:
        one_hot = np.eye(VOCAB_SIZE, dtype=np.float32)[tokens]
        feature_acts = sae.encode(torch.from_numpy(one_hot))
        return (feature_acts[..., FEATURE] > 0).numpy()

    train_tokens = rng.integers(0, VOCAB_SIZE, size=(BATCH, SEQ_LEN))
    detector = MonotoneTokenDetector(context_radius=2).fit(
        train_tokens, encode_firing(train_tokens)
    )
    heldout_tokens = rng.integers(0, VOCAB_SIZE, size=(BATCH, SEQ_LEN))
    scores = detector.score(heldout_tokens, encode_firing(heldout_tokens))
    assert scores.f1 == pytest.approx(1.0)
    assert [(lit.offset, lit.token_id) for lit in detector.literals] == [(0, MARKER_A)]
    assert f"tok{MARKER_A}" in detector.describe(lambda token_id: f"tok{token_id}")


def test_analysis_package_exports_token_detector():
    assert "MonotoneTokenDetector" in analysis.__all__
    assert "DetectorScores" in analysis.__all__
    tokens = np.array([[5, 3, 6, 3, 7, 3]])
    firing = np.array([[False, True, False, True, False, True]])
    detector = MonotoneTokenDetector(context_radius=1, min_support=1).fit(
        tokens, firing
    )
    assert [(lit.offset, lit.token_id) for lit in detector.literals] == [(0, 3)]
    assert detector.predict(tokens).tolist() == [[True, False, True, False]]
    scores = detector.score(tokens, firing)
    assert isinstance(scores, DetectorScores)
    assert scores.f1 == pytest.approx(1.0)
    silent = MonotoneTokenDetector(context_radius=1).fit(tokens, np.zeros_like(firing))
    assert not silent.predict(tokens).any()
    assert silent.score(tokens, np.zeros_like(firing)).f1 == 0.0
