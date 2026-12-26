import math

import pytest
import torch

from sae_lens.registry import get_sae_class, get_sae_training_class
from sae_lens.saes.dual_contrastive_sae import (
    DualContrastiveSAE,
    DualContrastiveSAEConfig,
    DualContrastiveTrainingSAE,
    DualContrastiveTrainingSAEConfig,
)
from sae_lens.saes.sae import SAE, TrainingSAE, TrainingSAEConfig, TrainStepInput
from tests.helpers import (
    assert_close,
    random_params,
    run_training_forward_pass_with_cache,
)

# control feature 0 reads the first input coordinate, variation feature 0
# reads the second one; everything else is zeroed out.
CRAFTED_W_ENC = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
CRAFTED_W_DEC = torch.tensor([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
# a grouped batch: two "works" on the control axis, two on the variation axis
CRAFTED_BATCH = torch.tensor([[2.0, 0.0], [3.0, 0.0], [0.0, 5.0], [0.0, 7.0]])
CRAFTED_EXPECTED_ACTS = torch.tensor(
    [
        [2.0, 0.0, 0.0, 0.0],
        [3.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 5.0, 0.0],
        [0.0, 0.0, 7.0, 0.0],
    ]
)


def build_crafted_sae(group_size: int | None = 2) -> DualContrastiveTrainingSAE:
    cfg = DualContrastiveTrainingSAEConfig(
        d_in=2,
        d_sae=4,
        n_control_features=2,
        k=1,
        group_size=group_size,
        rescale_acts_by_decoder_norm=False,
        decoder_init_norm=None,
        device="cpu",
        dtype="float32",
    )
    sae = DualContrastiveTrainingSAE(cfg)
    with torch.no_grad():
        sae.W_enc.copy_(CRAFTED_W_ENC)
        sae.W_dec.copy_(CRAFTED_W_DEC)
        sae.b_enc.zero_()
        sae.b_dec.zero_()
    return sae


def build_train_step_input(sae_in: torch.Tensor) -> TrainStepInput:
    return TrainStepInput(
        sae_in=sae_in,
        coefficients={},
        dead_neuron_mask=None,
        n_training_steps=0,
        is_logging_step=False,
    )


def make_work_performance_dirs(
    d_in: int, n_works: int, n_var_features: int
) -> tuple[torch.Tensor, torch.Tensor]:
    basis, _ = torch.linalg.qr(torch.randn(d_in, d_in))
    return basis[:, :n_works], basis[:, n_works : n_works + n_var_features]


def sample_work_performance_batch(
    work_dirs: torch.Tensor,
    var_dirs: torch.Tensor,
    group_size: int,
    work_magnitude: float = 3.0,
    n_var_active: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    # each group is one "work": a fixed shared direction plus per-sample
    # "performance" variation codes over disjoint directions
    d_in, n_works = work_dirs.shape
    n_var = var_dirs.shape[1]
    works = torch.randperm(n_works)
    xs, work_ids = [], []
    for work in works:
        base = work_magnitude * work_dirs[:, work]
        for _ in range(group_size):
            active = torch.randperm(n_var)[:n_var_active]
            var_code = torch.zeros(n_var)
            var_code[active] = 0.5 + 1.5 * torch.rand(n_var_active)
            xs.append(base + var_dirs @ var_code)
            work_ids.append(work)
    return torch.stack(xs), torch.tensor(work_ids)


def branch_alignment_metrics(
    sae: DualContrastiveTrainingSAE,
    x: torch.Tensor,
    work_ids: torch.Tensor,
    group_size: int,
) -> dict[str, float]:
    with torch.no_grad():
        acts = sae.encode(x)
        n_control = sae.n_control_features
        control = torch.nn.functional.normalize(acts[:, :n_control], dim=-1)
        variation = torch.nn.functional.normalize(acts[:, n_control:], dim=-1)
        same_work = work_ids[:, None] == work_ids[None, :]
        off_diag = ~torch.eye(len(x), dtype=torch.bool)
        same_cos_control = (control @ control.T)[same_work & off_diag].mean().item()
        diff_cos_control = (control @ control.T)[~same_work & off_diag].mean().item()
        variation_cos = variation @ variation.T
        same_cos_variation = variation_cos[same_work & off_diag].mean().item()
        recon_err = (sae.decode(acts) - x).pow(2).sum(-1).mean().item()
        rel_recon_err = recon_err / x.pow(2).sum(-1).mean().item()
        n_groups = len(x) // group_size
        grouped_control = acts[:, :n_control].reshape(n_groups, group_size, n_control)
        same_partner = grouped_control.roll(1, dims=1).reshape(-1, n_control)
        cross_partner = acts[:, :n_control].roll(group_size, dims=0)
        def swap_error(partner: torch.Tensor) -> float:
            swapped = sae.decode(torch.cat([partner, acts[:, n_control:]], dim=-1))
            return (swapped - x).pow(2).sum(-1).mean().item()
        swap_same_err = swap_error(same_partner)
        swap_cross_err = swap_error(cross_partner)
    return {
        "same_cos_control": same_cos_control,
        "diff_cos_control": diff_cos_control,
        "same_cos_variation": same_cos_variation,
        "rel_recon_err": rel_recon_err,
        "swap_same_err": swap_same_err,
        "swap_cross_err": swap_cross_err,
    }


def test_DualContrastiveTrainingSAEConfig_validates_branch_split():
    training_cfg = DualContrastiveTrainingSAEConfig(d_in=8, d_sae=10, k=2)
    inference_cfg = DualContrastiveSAEConfig(d_in=8, d_sae=10, k=2)
    assert training_cfg.n_control_features == 5
    assert inference_cfg.n_control_features == 5

    with pytest.raises(ValueError, match="n_control_features must be in"):
        DualContrastiveTrainingSAEConfig(d_in=8, d_sae=10, k=2, n_control_features=0)
    with pytest.raises(ValueError, match="n_control_features must be in"):
        DualContrastiveTrainingSAEConfig(d_in=8, d_sae=10, k=2, n_control_features=10)
    with pytest.raises(ValueError, match="k must fit inside each branch"):
        DualContrastiveTrainingSAEConfig(d_in=2, d_sae=4, k=3, n_control_features=2)
    with pytest.raises(ValueError, match="group_size must be at least 2"):
        DualContrastiveTrainingSAEConfig(d_in=2, d_sae=4, k=1, group_size=1)
    with pytest.raises(ValueError, match="use_sparse_activations"):
        DualContrastiveTrainingSAEConfig(
            d_in=2, d_sae=4, k=1, use_sparse_activations=True
        )


def test_DualContrastiveTrainingSAE_applies_topk_per_branch():
    sae = build_crafted_sae()

    feature_acts, hidden_pre = sae.encode_with_hidden_pre(CRAFTED_BATCH)

    assert_close(feature_acts, CRAFTED_EXPECTED_ACTS)
    assert_close(hidden_pre, CRAFTED_EXPECTED_ACTS)
    # each row keeps exactly k features per branch, and control activations
    # never leak into variation features (or the other way around)
    assert (feature_acts[:, :2] > 0).sum(-1).le(1).all()
    assert (feature_acts[:, 2:] > 0).sum(-1).le(1).all()
    assert_close(sae.decode(feature_acts), CRAFTED_BATCH)


def test_DualContrastiveTrainingSAE_group_losses_match_hand_computation():
    sae = build_crafted_sae(group_size=2)

    output = sae.training_forward_pass(build_train_step_input(CRAFTED_BATCH))

    # rows 0/1 have identical normalized control codes (cos=1) and rows 2/3
    # have all-zero control codes, so InfoNCE reduces to a closed form
    expected_contrastive = (2 * math.log(1 + 2 * math.exp(-10)) + 2 * math.log(3)) / 4
    assert output.losses["mse_loss"].item() == pytest.approx(0.0)
    assert output.losses["auxiliary_reconstruction_loss"].item() == pytest.approx(0.0)
    assert output.losses["control_contrastive_loss"].item() == pytest.approx(
        expected_contrastive, abs=1e-6
    )
    # only rows 0/1 have same-group partners with different control codes:
    # swapping 3 into row 0 (and 2 into row 1) costs (3-2)^2 each, and the
    # mean divides over all four rows
    assert output.losses["control_swap_reconstruction_loss"].item() == pytest.approx(
        0.5, abs=1e-6
    )
    assert output.loss.item() == pytest.approx(expected_contrastive + 0.5, abs=1e-6)


def test_DualContrastiveTrainingSAE_skips_group_losses_without_group_size():
    sae = build_crafted_sae(group_size=None)

    output = sae.training_forward_pass(build_train_step_input(CRAFTED_BATCH))

    assert set(output.losses) == {"mse_loss", "auxiliary_reconstruction_loss"}
    assert output.loss.item() == pytest.approx(0.0)


def test_DualContrastiveTrainingSAE_ignores_partial_groups():
    sae = build_crafted_sae(group_size=2)
    sae_in = torch.cat([CRAFTED_BATCH, torch.tensor([[9.0, 0.0]])])

    output = sae.training_forward_pass(build_train_step_input(sae_in))

    # the trailing row cannot form a full group, so the grouped losses only
    # see the first four rows and keep their hand-computed values
    assert output.sae_out.shape == sae_in.shape
    assert output.losses["control_contrastive_loss"].item() == pytest.approx(
        (2 * math.log(1 + 2 * math.exp(-10)) + 2 * math.log(3)) / 4, abs=1e-6
    )
    assert output.losses["control_swap_reconstruction_loss"].item() == pytest.approx(
        0.5, abs=1e-6
    )


def test_dual_contrastive_architecture_is_registered():
    assert get_sae_class("dual_contrastive") == (
        DualContrastiveSAE, DualContrastiveSAEConfig
    )
    assert get_sae_training_class("dual_contrastive") == (
        DualContrastiveTrainingSAE,
        DualContrastiveTrainingSAEConfig,
    )

    cfg = DualContrastiveTrainingSAEConfig(
        d_in=2, d_sae=4, k=1, group_size=2, contrastive_temperature=0.2
    )
    roundtrip_cfg = TrainingSAEConfig.from_dict(cfg.to_dict())
    assert isinstance(roundtrip_cfg, DualContrastiveTrainingSAEConfig)
    assert roundtrip_cfg.n_control_features == 2
    assert roundtrip_cfg.group_size == 2
    assert roundtrip_cfg.contrastive_temperature == 0.2

    roundtrip_sae = TrainingSAE.from_dict(cfg.to_dict())
    assert isinstance(roundtrip_sae, DualContrastiveTrainingSAE)


def test_DualContrastiveTrainingSAE_save_and_load_inference_sae(tmp_path):
    cfg = DualContrastiveTrainingSAEConfig(
        d_in=5, d_sae=10, k=2, group_size=2, device="cpu", dtype="float32"
    )
    training_sae = DualContrastiveTrainingSAE(cfg)
    random_params(training_sae)

    sae_in = torch.randn(30, training_sae.cfg.d_in)
    training_acts, _ = training_sae.encode_with_hidden_pre(sae_in)
    training_out = training_sae.decode(training_acts)

    model_path = str(tmp_path)
    training_sae.save_inference_model(model_path)

    inference_sae = SAE.load_from_disk(model_path, device="cpu")
    assert isinstance(inference_sae, DualContrastiveSAE)

    inference_acts = inference_sae.encode(sae_in)
    inference_out = inference_sae.decode(inference_acts)
    assert_close(training_acts, inference_acts)
    assert_close(training_out, inference_out)
    assert_close(training_sae(sae_in), inference_sae(sae_in))


def test_DualContrastiveTrainingSAE_training_forward_pass_hooks():
    sae = build_crafted_sae(group_size=None)
    step_input = build_train_step_input(CRAFTED_BATCH)
    raw_hidden_pre = sae.process_sae_in(CRAFTED_BATCH) @ sae.W_enc + sae.b_enc

    train_step_output, train_cache = run_training_forward_pass_with_cache(
        sae, step_input
    )
    assert train_cache["hook_sae_input"].equal(CRAFTED_BATCH)
    assert train_cache["hook_sae_acts_pre"].equal(raw_hidden_pre)
    assert train_cache["hook_sae_acts_post"].equal(train_step_output.feature_acts)
    assert train_cache["hook_sae_recons"].equal(train_step_output.sae_out)


def test_DualContrastiveTrainingSAE_learns_work_identity_from_grouped_batches():
    d_in, n_works, group_size = 16, 6, 4
    work_dirs, var_dirs = make_work_performance_dirs(d_in, n_works, 8)
    cfg = DualContrastiveTrainingSAEConfig(
        d_in=d_in,
        d_sae=48,
        k=2,
        group_size=group_size,
        device="cpu",
        dtype="float32",
    )
    sae = DualContrastiveTrainingSAE(cfg)
    optimizer = torch.optim.Adam(sae.parameters(), lr=1e-2)

    for _ in range(400):
        sae_in, _ = sample_work_performance_batch(work_dirs, var_dirs, group_size)
        output = sae.training_forward_pass(build_train_step_input(sae_in))
        output.loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    x_eval, work_ids = sample_work_performance_batch(work_dirs, var_dirs, group_size)
    metrics = branch_alignment_metrics(sae, x_eval, work_ids, group_size)

    # the control branch becomes a work signature: aligned within a work,
    # separated across works, and interchangeable within a work (the swap
    # reconstruction only works for same-work partners)
    assert metrics["same_cos_control"] > 0.9
    assert metrics["same_cos_control"] - metrics["diff_cos_control"] > 0.8
    assert metrics["same_cos_variation"] < metrics["same_cos_control"] - 0.4
    assert metrics["rel_recon_err"] < 0.15
    assert metrics["swap_cross_err"] > 10 * metrics["swap_same_err"]

