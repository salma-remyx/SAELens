import math

import pytest
import torch

from sae_lens.analysis import (
    coefficient_consistency,
    cross_seed_consistency,
    dictionary_consistency,
    match_dictionaries,
)
from sae_lens.saes.matching_pursuit_sae import MatchingPursuitSAE
from sae_lens.saes.standard_sae import StandardSAE
from tests.helpers import build_matching_pursuit_sae_cfg, build_sae_cfg


def _orthonormal_atoms(num_atoms: int, d_in: int) -> torch.Tensor:
    matrix = torch.randn(d_in, num_atoms)
    atoms, _ = torch.linalg.qr(matrix)
    return atoms.T.contiguous()


def _make_standard_sae(W_dec: torch.Tensor) -> StandardSAE:
    d_sae, d_in = W_dec.shape
    sae = StandardSAE(build_sae_cfg(d_in=d_in, d_sae=d_sae))
    with torch.no_grad():
        sae.W_dec.copy_(W_dec)
        sae.W_enc.copy_(W_dec.T.contiguous())
        sae.b_enc.zero_()
        sae.b_dec.zero_()
    return sae


def test_permuted_dictionary_pair_recovers_alignment_and_full_consistency():
    atoms = _orthonormal_atoms(num_atoms=16, d_in=32)
    permutation = torch.randperm(16)
    sae_a = _make_standard_sae(atoms)
    sae_b = _make_standard_sae(atoms[permutation])

    match = match_dictionaries(sae_a.W_dec, sae_b.W_dec)
    # sae_b's atom j is sae_a's atom permutation[j], so a's atom i matches b's
    # atom inverse(permutation)[i]; argsort inverts a permutation.
    assert torch.equal(match.b_indices[match.a_indices], torch.argsort(permutation))
    assert match.similarities.tolist() == pytest.approx([1.0] * 16, abs=1e-5)

    activations = torch.randn(2048, 32)
    assert dictionary_consistency(sae_a, sae_b) == pytest.approx(1.0, abs=1e-5)
    assert coefficient_consistency(sae_a, sae_b, activations) == pytest.approx(
        1.0, abs=1e-5
    )


def test_orthogonal_dictionaries_score_zero_dictionary_consistency():
    atoms = _orthonormal_atoms(num_atoms=16, d_in=32)
    sae_a = _make_standard_sae(atoms[:8])
    sae_b = _make_standard_sae(atoms[8:])
    activations = torch.randn(16384, 32)

    assert dictionary_consistency(sae_a, sae_b) == pytest.approx(0.0, abs=1e-6)
    # Coefficients of exactly orthogonal directions still correlate through
    # rectification: cos(relu(a), relu(b)) over many iid standard normal
    # samples converges to 1/pi.
    assert coefficient_consistency(sae_a, sae_b, activations) == pytest.approx(
        1 / math.pi, abs=0.03
    )


def test_half_shared_dictionary_scores_half_dictionary_consistency():
    atoms = _orthonormal_atoms(num_atoms=32, d_in=32)
    sae_a = _make_standard_sae(atoms[:16])
    shared_permutation = torch.randperm(8)
    W_dec_b = torch.cat([atoms[:8][shared_permutation], atoms[16:24]], dim=0)
    sae_b = _make_standard_sae(W_dec_b)

    match = match_dictionaries(sae_a.W_dec, sae_b.W_dec)
    assert match.similarities.mean().item() == pytest.approx(0.5, abs=1e-5)
    mapping = torch.empty(16, dtype=torch.long)
    mapping[match.a_indices] = match.b_indices
    # the 8 exactly-shared atoms are forced matches; the other 8 pairs are
    # exactly orthogonal
    assert torch.allclose(sae_b.W_dec[mapping[:8]], sae_a.W_dec[:8], atol=1e-6)


def test_cross_seed_consistency_with_extra_latents_in_one_run():
    atoms = _orthonormal_atoms(num_atoms=24, d_in=32)
    subset = torch.randperm(24)[:16]
    sae_a = _make_standard_sae(atoms[subset])
    sae_b = _make_standard_sae(atoms)
    activations = torch.randn(2048, 32)

    result = cross_seed_consistency(sae_a, sae_b, activations, batch_size=512)

    assert result.dictionary_consistency == pytest.approx(1.0, abs=1e-5)
    assert result.coefficient_consistency == pytest.approx(1.0, abs=1e-5)
    assert result.match.similarities.shape[0] == 16
    assert torch.equal(result.match.b_indices[result.match.a_indices], subset)
    assert result.to_log_dict() == {
        "dictionary_consistency": pytest.approx(1.0, abs=1e-5),
        "coefficient_consistency": pytest.approx(1.0, abs=1e-5),
        "num_matched_atoms": 16,
    }


def test_matching_pursuit_pair_scores_full_consistency():
    atoms = _orthonormal_atoms(num_atoms=16, d_in=16)
    permutation = torch.randperm(16)
    sae_a = MatchingPursuitSAE(
        build_matching_pursuit_sae_cfg(d_in=16, d_sae=16, residual_threshold=1e-4)
    )
    sae_b = MatchingPursuitSAE(
        build_matching_pursuit_sae_cfg(d_in=16, d_sae=16, residual_threshold=1e-4)
    )
    with torch.no_grad():
        sae_a.W_dec.copy_(atoms)
        sae_b.W_dec.copy_(atoms[permutation])

    coefficients = (torch.randn(2048, 16) * (torch.rand(2048, 16) < 0.25)).relu()
    activations = coefficients @ atoms

    result = cross_seed_consistency(sae_a, sae_b, activations)
    assert result.dictionary_consistency == pytest.approx(1.0, abs=1e-5)
    assert result.coefficient_consistency == pytest.approx(1.0, abs=1e-6)
