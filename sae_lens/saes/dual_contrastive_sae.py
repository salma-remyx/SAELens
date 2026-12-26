"""Dual-contrastive SAE: factor activations into control and variation features.

Adapted from "Dual-Contrastive Sparse Autoencoders Reveal Features of Musical
Interpretation" (arXiv:2612.41246), which trains a two-branch TopK sparse
autoencoder with one shared decoder and uses coarse group-level metadata to
factor a frozen model's residual stream into a group-identity subspace and a
per-sample variation subspace.

The two branches are disjoint feature slices of a single dictionary:

- control features ``[0, n_control_features)`` encode what is shared by all
  samples of the same group (the paper's "work identity"),
- variation features ``[n_control_features, d_sae)`` encode what makes each
  sample unique (the paper's "performance variation").

Each branch is TopK-activated independently (the paper's two TopK branches) and
both are decoded by the same shared decoder. Group membership reaches the
losses through the batch layout rather than a metadata channel: in grouped
batch mode (``group_size``), consecutive ``group_size`` rows of each training
batch belong to the same group, so the existing ``DataProvider`` and
``TrainStepInput`` contracts carry the grouping without any data-path changes.

The group-conditioned losses are calculated in ``calculate_aux_loss`` (called
every training step by ``TrainingSAE.training_forward_pass``):

- ``control_contrastive_loss``: InfoNCE over L2-normalized control codes, with
  same-group samples as positives and other-group samples as negatives. This
  pulls the control codes of one group together and pushes different groups
  apart, so control codes become a signature of the group.
- ``control_swap_reconstruction_loss``: reconstructs each sample from a
  same-group partner's control code plus its own variation code, which makes
  control codes interchangeable within a group and pushes the variation branch
  to carry the sample-specific residual.

Importing this module registers the architecture ("dual_contrastive") with both
the inference and training registries, so ``SAE.load_from_disk``,
``TrainingSAE.from_dict`` and the SAE training runners can dispatch to it. With
``group_size=None`` the group-conditioned losses are skipped and the SAE trains
as a plain two-branch TopK SAE (reconstruction plus the standard dead-neuron
auxiliary loss).
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from typing_extensions import override

from sae_lens.registry import register_sae_class, register_sae_training_class
from sae_lens.saes.sae import SAEConfig, TrainStepInput, _disable_hooks
from sae_lens.saes.topk_sae import (
    TopKSAE,
    TopKSAEConfig,
    TopKTrainingSAE,
    TopKTrainingSAEConfig,
)


def _resolve_n_control_features(d_sae: int, n_control_features: int | None) -> int:
    """Resolve the control-branch width, defaulting to half the dictionary."""
    return d_sae // 2 if n_control_features is None else n_control_features


def _split_branch_acts(
    activation_fn: Callable[[torch.Tensor], torch.Tensor],
    hidden_pre: torch.Tensor,
    n_control_features: int,
) -> torch.Tensor:
    """
    Apply a TopK-style activation independently to the control and variation
    slices of full-width pre-activations, returning the concatenated codes.
    """
    control_acts = activation_fn(hidden_pre[..., :n_control_features])
    variation_acts = activation_fn(hidden_pre[..., n_control_features:])
    return torch.cat([control_acts, variation_acts], dim=-1)


def _validate_branch_split(d_sae: int, n_control_features: int, k: int) -> None:
    """Check that the branch split leaves room for k features per branch."""
    n_variation_features = d_sae - n_control_features
    if not 0 < n_control_features < d_sae:
        raise ValueError(
            f"n_control_features must be in (0, d_sae); got "
            f"n_control_features={n_control_features}, d_sae={d_sae}."
        )
    if k > min(n_control_features, n_variation_features):
        raise ValueError(
            f"k must fit inside each branch: k={k} exceeds one of "
            f"n_control_features={n_control_features}, "
            f"n_variation_features={n_variation_features}."
        )


@dataclass
class DualContrastiveSAEConfig(TopKSAEConfig):
    """
    Configuration class for the inference-only DualContrastiveSAE.

    The dictionary is split into a control branch (features
    [0, n_control_features)) and a variation branch (features
    [n_control_features, d_sae)); each branch keeps its top k features active,
    and both branches are decoded by one shared decoder.

    Args:
        k (int): Per-branch number of active features. Inherited from
            TopKSAEConfig, and must fit inside each branch.
        n_control_features (int | None): Number of dictionary features reserved
            for the control branch. The remaining features form the variation
            branch. None resolves to d_sae // 2.
        rescale_acts_by_decoder_norm (bool): Whether to treat the decoder as if
            it was already normalized. Inherited from TopKSAEConfig.
        d_in (int): Input dimension (dimensionality of the activations being
            encoded). Inherited from SAEConfig.
        d_sae (int): SAE latent dimension (total features across both
            branches). Inherited from SAEConfig.
        dtype (str): Data type for the SAE parameters. Inherited from SAEConfig.
        device (str): Device to place the SAE on. Inherited from SAEConfig.
        apply_b_dec_to_input (bool): Whether to apply decoder bias to the input
            before encoding. Inherited from SAEConfig.
        normalize_activations (str): Normalization strategy for input
            activations. Inherited from SAEConfig.
        metadata (SAEMetadata): Metadata about the SAE. Inherited from SAEConfig.
    """

    n_control_features: int | None = None

    @override
    @classmethod
    def architecture(cls) -> str:
        return "dual_contrastive"

    @override
    def __post_init__(self) -> None:
        super().__post_init__()
        self.n_control_features = _resolve_n_control_features(
            self.d_sae, self.n_control_features
        )
        _validate_branch_split(self.d_sae, self.n_control_features, self.k)


class DualContrastiveSAE(TopKSAE):
    """
    Inference-only dual-contrastive SAE, matching the encode of
    DualContrastiveTrainingSAE: TopK is applied independently to the control
    and variation slices of the dictionary.
    """

    cfg: DualContrastiveSAEConfig  # type: ignore[assignment]

    def __init__(self, cfg: DualContrastiveSAEConfig, use_error_term: bool = False):
        super().__init__(cfg, use_error_term)

    @property
    def n_control_features(self) -> int:
        """Resolved control-branch width (features [0, n_control_features))."""
        return _resolve_n_control_features(self.cfg.d_sae, self.cfg.n_control_features)

    @override
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Converts input x into feature activations, keeping the top k features
        of each branch.
        """
        sae_in = self.process_sae_in(x)
        hidden_pre = self.hook_sae_acts_pre(sae_in @ self.W_enc + self.b_enc)
        if self.cfg.rescale_acts_by_decoder_norm:
            hidden_pre = hidden_pre * self.W_dec.norm(dim=-1)
        feature_acts = _split_branch_acts(
            self.activation_fn, hidden_pre, self.n_control_features
        )
        return self.hook_sae_acts_post(feature_acts)


@dataclass
class DualContrastiveTrainingSAEConfig(TopKTrainingSAEConfig):
    """
    Configuration class for training a DualContrastiveTrainingSAE.

    The dictionary is split into a control branch (features
    [0, n_control_features)) and a variation branch (features
    [n_control_features, d_sae)). Each branch applies TopK with the same k,
    and both branches are decoded by one shared decoder.

    Args:
        n_control_features (int | None): Number of dictionary features reserved
            for the control (group-identity) branch. The remaining
            d_sae - n_control_features features form the variation branch.
            None resolves to d_sae // 2.
        group_size (int | None): Number of consecutive samples per group in a
            grouped training batch. The group-conditioned losses are skipped
            when None.
        contrastive_loss_coefficient (float): Weight of the InfoNCE loss that
            aligns control codes within groups.
        contrastive_temperature (float): Temperature of the control-code InfoNCE
            loss.
        swap_loss_coefficient (float): Weight of the same-group control-swap
            reconstruction loss.
        k (int): Per-branch number of active features. Inherited from
            TopKTrainingSAEConfig, and must fit inside each branch.
        use_sparse_activations (bool): Not supported by this architecture.
            Inherited from TopKTrainingSAEConfig.
        aux_loss_coefficient (float): Coefficient for the dead-neuron auxiliary
            loss. Inherited from TopKTrainingSAEConfig.
        rescale_acts_by_decoder_norm (bool): Treat the decoder as if it was
            already normalized. Inherited from TopKTrainingSAEConfig.
        decoder_init_norm (float | None): Norm to initialize decoder weights to.
            Inherited from TrainingSAEConfig.
        d_in (int): Input dimension (dimensionality of the activations being
            encoded). Inherited from SAEConfig.
        d_sae (int): SAE latent dimension (total features across both
            branches). Inherited from SAEConfig.
        dtype (str): Data type for the SAE parameters. Inherited from SAEConfig.
        device (str): Device to place the SAE on. Inherited from SAEConfig.
        apply_b_dec_to_input (bool): Whether to apply decoder bias to the input
            before encoding. Inherited from SAEConfig.
        normalize_activations (str): Normalization strategy for input
            activations. Inherited from SAEConfig.
        metadata (SAEMetadata): Metadata about the SAE training. Inherited from
            SAEConfig.
    """

    n_control_features: int | None = None
    group_size: int | None = None
    contrastive_loss_coefficient: float = 1.0
    contrastive_temperature: float = 0.1
    swap_loss_coefficient: float = 1.0

    @override
    @classmethod
    def architecture(cls) -> str:
        return "dual_contrastive"

    @override
    def get_inference_config_class(self) -> type[SAEConfig]:
        return DualContrastiveSAEConfig

    @override
    def __post_init__(self) -> None:
        super().__post_init__()
        self.n_control_features = _resolve_n_control_features(
            self.d_sae, self.n_control_features
        )
        _validate_branch_split(self.d_sae, self.n_control_features, self.k)
        if self.group_size is not None and self.group_size < 2:
            raise ValueError(
                f"group_size must be at least 2 when set; got {self.group_size}."
            )
        if self.use_sparse_activations:
            raise ValueError(
                "DualContrastiveTrainingSAE does not support "
                "use_sparse_activations (the two branch activations are "
                "concatenated densely)."
            )


class DualContrastiveTrainingSAE(TopKTrainingSAE):
    """
    Two-branch TopK SAE that factors activations into control and variation features.

    The control branch (features [0, n_control_features)) is trained to be a
    group signature, while the variation branch carries what makes each sample
    unique. In grouped batch mode (group_size), consecutive group_size rows of
    each training batch belong to the same group, and the group-conditioned
    contrastive and swap losses are calculated on top of the standard TopK
    training losses. See the module docstring for details.
    """

    cfg: DualContrastiveTrainingSAEConfig  # type: ignore[assignment]

    def __init__(
        self, cfg: DualContrastiveTrainingSAEConfig, use_error_term: bool = False
    ):
        super().__init__(cfg, use_error_term)

    @property
    def n_control_features(self) -> int:
        """Resolved control-branch width (features [0, n_control_features))."""
        return _resolve_n_control_features(self.cfg.d_sae, self.cfg.n_control_features)

    @override
    def encode_with_hidden_pre(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Similar to the base TopK method: calculate pre-activations, then apply
        TopK independently to the control and variation slices of them.
        """
        sae_in = self.process_sae_in(x)
        hidden_pre = self.hook_sae_acts_pre(sae_in @ self.W_enc + self.b_enc)

        if self.cfg.rescale_acts_by_decoder_norm:
            hidden_pre = hidden_pre * self.W_dec.norm(dim=-1)

        feature_acts = self.hook_sae_acts_post(
            _split_branch_acts(self.activation_fn, hidden_pre, self.n_control_features)
        )
        return feature_acts, hidden_pre

    @override
    def calculate_aux_loss(
        self,
        step_input: TrainStepInput,
        feature_acts: torch.Tensor,
        hidden_pre: torch.Tensor,
        sae_out: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        losses: dict[str, torch.Tensor] = {
            "auxiliary_reconstruction_loss": self.calculate_topk_aux_loss(
                sae_in=step_input.sae_in,
                sae_out=sae_out,
                hidden_pre=hidden_pre,
                dead_neuron_mask=step_input.dead_neuron_mask,
            )
        }
        if self.cfg.group_size is None:
            return losses

        flat_acts = feature_acts.reshape(-1, self.cfg.d_sae)
        flat_in = step_input.sae_in.reshape(-1, self.cfg.d_in)
        n_groups = flat_acts.shape[0] // self.cfg.group_size
        if n_groups < 1:
            # only a partial group is left in the batch; skip the conditioned losses
            return losses

        n_grouped = n_groups * self.cfg.group_size
        n_control = self.n_control_features
        control_acts = flat_acts[:n_grouped, :n_control]
        variation_acts = flat_acts[:n_grouped, n_control:]
        losses["control_contrastive_loss"] = (
            self.cfg.contrastive_loss_coefficient
            * self.calculate_control_contrastive_loss(control_acts, n_groups)
        )
        losses["control_swap_reconstruction_loss"] = (
            self.cfg.swap_loss_coefficient
            * self.calculate_control_swap_reconstruction_loss(
                control_acts=control_acts,
                variation_acts=variation_acts,
                sae_in=flat_in[:n_grouped],
                n_groups=n_groups,
            )
        )
        return losses

    def calculate_control_contrastive_loss(
        self,
        control_acts: torch.Tensor,
        n_groups: int,
    ) -> torch.Tensor:
        """
        InfoNCE loss over L2-normalized control codes, using same-group samples
        as positives and other-group samples as negatives.

        Args:
            control_acts: control-branch activations of shape
                (n_groups * group_size, n_control_features).
            n_groups: number of groups along the first dimension.

        Returns:
            Scalar contrastive loss pulling same-group control codes together.
        """
        group_size = control_acts.shape[0] // n_groups
        codes = torch.nn.functional.normalize(control_acts, dim=-1)
        n_samples = codes.shape[0]
        logits = codes @ codes.T / self.cfg.contrastive_temperature

        group_ids = torch.arange(n_samples, device=codes.device) // group_size
        same_group = group_ids[:, None] == group_ids[None, :]
        is_self = torch.eye(n_samples, dtype=torch.bool, device=codes.device)
        # exclude each code from its own positive and negative sets
        logits = logits.masked_fill(is_self, -torch.inf)
        positive_mask = same_group & ~is_self

        log_denominator = torch.logsumexp(logits, dim=-1)
        log_numerator = torch.logsumexp(
            logits.masked_fill(~positive_mask, -torch.inf), dim=-1
        )
        return (log_denominator - log_numerator).mean()

    def calculate_control_swap_reconstruction_loss(
        self,
        control_acts: torch.Tensor,
        variation_acts: torch.Tensor,
        sae_in: torch.Tensor,
        n_groups: int,
    ) -> torch.Tensor:
        """
        Reconstruction loss for same-group control swaps: each sample is
        decoded from the next same-group sample's control code plus its own
        variation code.

        Args:
            control_acts: control-branch activations of shape
                (n_groups * group_size, n_control_features).
            variation_acts: variation-branch activations of shape
                (n_groups * group_size, n_variation_features).
            sae_in: the SAE inputs for the same rows, of shape
                (n_groups * group_size, d_in).
            n_groups: number of groups along the first dimension.

        Returns:
            Scalar reconstruction loss making control codes interchangeable
            within a group.
        """
        group_size = control_acts.shape[0] // n_groups
        n_control = control_acts.shape[-1]
        control = control_acts.reshape(n_groups, group_size, n_control)
        partner_control = control.roll(shifts=1, dims=1).reshape(-1, n_control)
        swapped_acts = torch.cat([partner_control, variation_acts], dim=-1)
        # bypass the SAE hooks so the swap decode does not pollute caches of
        # the main reconstruction
        with _disable_hooks(self):
            swapped_out = self.decode(swapped_acts)
        return self.mse_loss_fn(swapped_out, sae_in).sum(dim=-1).mean()


register_sae_class(
    "dual_contrastive",
    DualContrastiveSAE,
    DualContrastiveSAEConfig,
)
register_sae_training_class(
    "dual_contrastive",
    DualContrastiveTrainingSAE,
    DualContrastiveTrainingSAEConfig,
)
