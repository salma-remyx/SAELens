"""Typical workflow for measuring whether feature ablations carry across SAE seeds.

Runs the measurement of "Carrying Feature Ablations Across Sparse Autoencoder
Seeds" (https://arxiv.org/abs/2611.34637) end to end on a small offline model:
match two SAEs on the same site feature by feature, remove each well-matched
feature from one SAE and its match from the other, and compare the changes in
the model's output. Two SAEs that share part of their feature set stand in for
two training runs that learned overlapping features; the rest of their features
stay independent, as unshared features do across seeds.

To reproduce the paper's setting, swap in a real model and two SAEs trained from
different seeds on the same `hook_name`; the calls below stay the same.
"""

import torch
from transformer_lens import HookedTransformerConfig

from sae_lens.analysis.ablation_carry import (
    ablation_layer_deltas,
    evaluate_carry,
    match_feature_directions,
    measure_ablation_carry,
)
from sae_lens.analysis.hooked_sae_transformer import HookedSAETransformer
from sae_lens.saes.sae import SAEMetadata
from sae_lens.saes.standard_sae import StandardSAE, StandardSAEConfig

D_MODEL = 32
D_SAE = 96
NUM_SHARED = 24
MATCH_SIMILARITY_THRESHOLD = 0.9
HOOK_NAME = "blocks.0.hook_mlp_out"


def make_model() -> HookedSAETransformer:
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


def make_sae() -> StandardSAE:
    cfg = StandardSAEConfig(
        d_in=D_MODEL,
        d_sae=D_SAE,
        dtype="float32",
        device="cpu",
        metadata=SAEMetadata(
            model_name="workflow-model",
            hook_name=HOOK_NAME,
            hook_head_index=None,
            prepend_bos=False,
        ),
    )
    return StandardSAE(cfg)


def make_seed_pair() -> tuple[StandardSAE, StandardSAE]:
    """Two SAEs sharing their first NUM_SHARED features, independent elsewhere."""
    sae_a = make_sae()
    sae_b = make_sae()
    with torch.no_grad():
        sae_b.W_dec[:NUM_SHARED] = sae_a.W_dec[:NUM_SHARED]
        sae_b.W_enc[:, :NUM_SHARED] = sae_a.W_enc[:, :NUM_SHARED]
        sae_b.b_enc[:NUM_SHARED] = sae_a.b_enc[:NUM_SHARED]
    return sae_a, sae_b


def test_typical_ablation_carry_workflow():
    model = make_model()
    sae_a, sae_b = make_seed_pair()
    tokens = torch.randint(0, 100, (2, 16))

    matches = match_feature_directions(sae_a.W_dec, sae_b.W_dec)
    well_matched = [
        match for match in matches if match.similarity > MATCH_SIMILARITY_THRESHOLD
    ]
    indices = [match.index_a for match in well_matched]

    carried = measure_ablation_carry(
        model, sae_a, sae_b, tokens, feature_indices=indices
    )
    shuffled_control = measure_ablation_carry(
        model,
        sae_a,
        sae_b,
        tokens,
        feature_indices=indices,
        shuffle_matches=True,
    )
    random_directions_control = measure_ablation_carry(
        model, sae_a, make_sae(), tokens, feature_indices=indices
    )

    _, cache = model.run_with_cache_with_saes(tokens, saes=[sae_a])
    site_activations = cache[f"{HOOK_NAME}.hook_sae_input"]
    screened = evaluate_carry(
        ablation_layer_deltas(sae_a, site_activations, indices),
        ablation_layer_deltas(
            sae_b, site_activations, [match.index_b for match in well_matched]
        ),
        well_matched,
    )

    print(f"measured {len(well_matched)} well-matched feature pairs")
    print(f"output measurement carry fraction: {carried.carry_fraction:.3f}")
    print(f"shuffled matches control fraction: {shuffled_control.carry_fraction:.3f}")
    print(
        f"random directions control fraction: {random_directions_control.carry_fraction:.3f}"
    )
    print(f"layer screen carry fraction: {screened.carry_fraction:.3f}")

    assert 0.0 <= carried.carry_fraction <= 1.0
    assert 0.0 <= shuffled_control.carry_fraction <= 1.0
    assert 0.0 <= random_directions_control.carry_fraction <= 1.0
    for pair in carried.pairs:
        if pair.evaluated:
            assert -1.0 <= pair.cosine <= 1.0
            assert pair.relative_error >= 0.0
    # The layer screen only sees the shared site, so it rates every well-matched
    # pair as carrying; the output measurement is what catches the pairs that do
    # not survive the rest of the model.
    assert screened.carry_fraction == 1.0
    assert carried.carry_fraction <= screened.carry_fraction
