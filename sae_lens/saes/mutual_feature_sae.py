"""
Sparse autoencoders that align their features with a training ensemble.

Adapted from "Enhancing Neural Network Interpretability with Feature-Aligned
Sparse Autoencoders" (https://arxiv.org/abs/2411.01220), which proposes Mutual
Feature Regularization (MFR): SAEs trained in parallel on the same activations
penalize disagreement between their feature dictionaries, on the evidence that
directions recovered independently by several SAEs are more likely to be
features of the input than directions recovered by only one.

The MFR penalty is the paper's Mean Max Cosine Similarity (MMCS) term: each SAE
pays `1 - MMCS(own decoder directions -> peer decoder directions)`, averaged
over the other SAEs in its ensemble, scaled by a coefficient (the paper uses
alpha / C(N, 2) summed over SAE pairs; with one term per ordered pair this is
the same penalty up to the direction assignment the paper makes arbitrarily,
since MMCS is asymmetric).

Members coordinate through a module-level registry keyed by
`mfr_ensemble`: SAEs that share an ensemble name regularize towards each
other, so no changes to the training loop are needed. Train the members with
`MultiSAETrainer` / `MultiSAETrainingRunner` (all architectures set to
"mutual_feature_batchtopk" and the same `mfr_ensemble`) so that every member
sees the same batches. Importing this module registers the architecture with
the SAELens training registry.

Adaptations for the SAELens training loop:

- Each SAE pulls towards its peers' current decoder directions with the peers
  detached, rather than backpropagating one joint loss through all SAEs. The
  repo's trainers step each SAE's optimizer independently (in lockstep), so a
  shared backward pass would apply cross-SAE gradients at the wrong optimizer
  step; detaching keeps every member's update well-defined while preserving
  the mutual attraction.
- The paper's warmup of the MFR coefficient uses the repo's linear
  `CoefficientScheduler` (via `mfr_warm_up_steps`) instead of a cosine schedule.
- The paper's conditional reinitialization of inactive features is left to the
  repo's existing dead-feature machinery (the TopK auxiliary reconstruction
  loss driven by `dead_neuron_mask`).
"""

import warnings
import weakref
from dataclasses import dataclass

import torch
from typing_extensions import override

from sae_lens.registry import register_sae_training_class
from sae_lens.saes.batchtopk_sae import (
    BatchTopKTrainingSAE,
    BatchTopKTrainingSAEConfig,
)
from sae_lens.saes.sae import (
    TrainCoefficientConfig,
    TrainStepInput,
    TrainStepOutput,
)

# Ensemble name -> members, keyed by id() and held weakly so that
# garbage-collected SAEs (e.g. from an earlier run in the same process)
# drop out of their ensemble automatically.
_MFR_ENSEMBLES: dict[
    str, "weakref.WeakValueDictionary[int, MutualFeatureBatchTopKTrainingSAE]"
] = {}


def mean_max_cosine_similarity(
    directions: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    """
    Mean over the rows of `directions` of the maximum cosine similarity to any
    row of `targets`.

    Both tensors hold one feature direction per row, e.g. rows of `W_dec` with
    shape (d_sae, d_in). This is the MMCS alignment measure between two feature
    dictionaries. It is asymmetric: each row of `directions` picks its own best
    match among the rows of `targets`, so dictionaries of different sizes can
    be compared.
    """
    directions_norm = directions.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    targets_norm = targets.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    similarities = (directions / directions_norm) @ (targets / targets_norm).T
    return similarities.max(dim=-1).values.mean()


@dataclass
class MutualFeatureBatchTopKTrainingSAEConfig(BatchTopKTrainingSAEConfig):
    """
    Configuration class for training a MutualFeatureBatchTopKTrainingSAE.

    Args:
        mfr_ensemble (str | None): Name shared by the SAEs that should regularize
            towards each other. SAEs with the same name form an ensemble; None
            disables the mutual feature regularization loss entirely.
        mfr_coefficient (float): Coefficient on the mutual feature regularization
            loss. The paper uses 3.0 for its synthetic experiments.
        mfr_warm_up_steps (int): Number of steps over which the coefficient ramps
            linearly up to `mfr_coefficient`. The paper warms up over 100 steps.
        k (float): Average number of features to keep active across the batch.
            Inherited from BatchTopKTrainingSAEConfig.
        topk_threshold_lr (float): Learning rate for updating the global topk threshold.
            Inherited from BatchTopKTrainingSAEConfig.
        aux_loss_coefficient (float): Coefficient for the auxiliary loss that encourages
            dead neurons to learn useful features. Inherited from TopKTrainingSAEConfig.
        rescale_acts_by_decoder_norm (bool): Treat the decoder as if it was already normalized.
            Inherited from TopKTrainingSAEConfig.
        decoder_init_norm (float | None): Norm to initialize decoder weights to.
            Inherited from TrainingSAEConfig.
        d_in (int): Input dimension (dimensionality of the activations being encoded).
            Inherited from SAEConfig.
        d_sae (int): SAE latent dimension (number of features in the SAE).
            Inherited from SAEConfig.
        dtype (str): Data type for the SAE parameters. Inherited from SAEConfig.
        device (str): Device to place the SAE on. Inherited from SAEConfig.
    """

    mfr_ensemble: str | None = None
    mfr_coefficient: float = 3.0
    mfr_warm_up_steps: int = 100

    @override
    @classmethod
    def architecture(cls) -> str:
        return "mutual_feature_batchtopk"


class MutualFeatureBatchTopKTrainingSAE(BatchTopKTrainingSAE):
    """
    BatchTopK Training SAE whose features are aligned with a training ensemble.

    Every member of an ensemble (same `mfr_ensemble` name) is trained on the
    same activations and pays an MFR loss pulling each of its decoder feature
    directions towards the closest direction of every other member, so
    independently initialized SAEs converge on similar features. Train members
    together with `MultiSAETrainer` so they see identical batches.

    After training, MutualFeatureBatchTopK SAEs are saved as JumpReLU SAEs.
    """

    cfg: MutualFeatureBatchTopKTrainingSAEConfig  # type: ignore[assignment]

    _last_mmcs: torch.Tensor | None
    _warned_no_peers: bool

    def __init__(
        self,
        cfg: MutualFeatureBatchTopKTrainingSAEConfig,
        use_error_term: bool = False,
    ):
        super().__init__(cfg, use_error_term)
        self._last_mmcs = None
        self._warned_no_peers = False
        if cfg.mfr_ensemble is not None:
            ensemble = _MFR_ENSEMBLES.setdefault(
                cfg.mfr_ensemble, weakref.WeakValueDictionary()
            )
            ensemble[id(self)] = self

    @override
    def get_coefficients(self) -> dict[str, TrainCoefficientConfig | float]:
        return {
            "mfr_coefficient": TrainCoefficientConfig(
                value=self.cfg.mfr_coefficient,
                warm_up_steps=self.cfg.mfr_warm_up_steps,
            )
        }

    def _ensemble_peers(self) -> list["MutualFeatureBatchTopKTrainingSAE"]:
        if self.cfg.mfr_ensemble is None:
            return []
        ensemble = _MFR_ENSEMBLES[self.cfg.mfr_ensemble]
        return [sae for member_id, sae in ensemble.items() if member_id != id(self)]

    def calculate_mfr_penalty(self) -> torch.Tensor:
        """
        Mean over ensemble peers of `1 - MMCS(own W_dec rows -> peer W_dec rows)`.

        Peer directions are detached and moved to this SAE's device, so
        gradients only flow into this SAE's own decoder (each member pulls
        itself towards the ensemble, never pushes its peers). Returns a zero
        tensor when the SAE has no peers.
        """
        peers = self._ensemble_peers()
        if not peers:
            self._last_mmcs = None
            if self.cfg.mfr_ensemble is not None and not self._warned_no_peers:
                self._warned_no_peers = True
                warnings.warn(
                    f"MFR ensemble '{self.cfg.mfr_ensemble}' has no other SAEs, "
                    "so the mutual feature regularization loss is zero. Train at "
                    "least two SAEs with the same mfr_ensemble name together.",
                    stacklevel=2,
                )
            return self.W_dec.new_tensor(0.0)

        mmcs_values = []
        for peer in peers:
            if peer.cfg.d_in != self.cfg.d_in:
                raise ValueError(
                    "MFR ensemble members must share d_in to compare feature "
                    f"directions; got {self.cfg.d_in} vs {peer.cfg.d_in}."
                )
            peer_directions = peer.W_dec.detach().to(self.W_dec.device)
            # MMCS is a cosine of dot products, so compute it in float32 even
            # when the surrounding step runs under bf16 autocast.
            with torch.autocast(self.W_dec.device.type, enabled=False):
                mmcs_values.append(
                    mean_max_cosine_similarity(
                        self.W_dec.float(), peer_directions.float()
                    )
                )
        mean_mmcs = torch.stack(mmcs_values).mean()
        self._last_mmcs = mean_mmcs.detach()
        return 1 - mean_mmcs

    @override
    def calculate_aux_loss(
        self,
        step_input: TrainStepInput,
        feature_acts: torch.Tensor,
        hidden_pre: torch.Tensor,
        sae_out: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        aux_losses = super().calculate_aux_loss(
            step_input=step_input,
            feature_acts=feature_acts,
            hidden_pre=hidden_pre,
            sae_out=sae_out,
        )
        coefficient = step_input.coefficients.get(
            "mfr_coefficient", self.cfg.mfr_coefficient
        )
        aux_losses["mfr_loss"] = coefficient * self.calculate_mfr_penalty()
        return aux_losses

    @override
    def training_forward_pass(self, step_input: TrainStepInput) -> TrainStepOutput:
        output = super().training_forward_pass(step_input)
        if self._last_mmcs is not None:
            output.metrics["mfr_mmcs"] = self._last_mmcs
        return output


register_sae_training_class(
    "mutual_feature_batchtopk",
    MutualFeatureBatchTopKTrainingSAE,
    MutualFeatureBatchTopKTrainingSAEConfig,
)
