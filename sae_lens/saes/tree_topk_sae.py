"""TopK SAE training with binary-tree sibling locality.

Adapted from HaarSAE: "A Concept Is a Neighbourhood, Not an Atom"
(https://arxiv.org/abs/2612.07792). Concepts are often carried by neighbourhoods
of correlated dictionary atoms rather than single atoms, so two inputs of the
same concept can activate disjoint index sets. Training with a Haar-wavelet
proximity loss organizes the atoms of a flat top-k SAE into a fixed binary tree
with semantic locality, at negligible reconstruction cost.

The dictionary atoms are identified with the leaves of a fixed binary tree over
the feature indices (atoms ``2i`` and ``2i+1`` are siblings), and a single loss
is added between the post-ReLU pre-top-k activation profiles of sibling atoms:
the mean squared difference between sibling profiles, where a subtree profile
is the average of the profiles of the leaves it contains. Sibling atoms should
co-fire, sibling subtrees should carry the same concepts, and so on at every
tree level. Every sibling comparison in the tree enters the mean with equal
weight; this per-comparison weighting is what lets the loss organize the tree,
since the orthonormal-Haar alternative equals the (order-independent) spread of
the leaf profiles around their mean and so cannot favour any tree arrangement.

The forward pass, decoder, sparsity rule, and inference code are unchanged from
a TopK SAE. The weight of the proximity loss is reverse-annealed (strong early
in training, exactly zero at the end), so the final objective is plain
reconstruction and the trained SAE is saved and loaded as an ordinary
``TopKSAE``.
"""

from dataclasses import dataclass

import torch
from typing_extensions import override

from sae_lens.registry import register_sae_class, register_sae_training_class
from sae_lens.saes.sae import TrainStepInput
from sae_lens.saes.topk_sae import (
    TopKSAE,
    TopKSAEConfig,
    TopKTrainingSAE,
    TopKTrainingSAEConfig,
)


def calculate_sibling_proximity_loss(
    post_relu_activations: torch.Tensor,
) -> torch.Tensor:
    """
    Calculate the Haar-wavelet proximity loss between sibling atoms.

    Treats the feature dimension of ``post_relu_activations`` as the leaves of
    a fixed binary tree (features ``2i`` and ``2i+1`` are siblings). The
    activation profile of a subtree is the average of the leaf profiles it
    contains, and the loss is the mean over all ``(d_sae - 1)`` sibling
    comparisons in the tree and over the batch of the squared difference
    between the profiles of a sibling pair, so minimizing this loss makes
    tree-nearby atoms co-fire.

    Args:
        post_relu_activations (torch.Tensor): Post-ReLU pre-top-k encoder
            activations of shape (batch_size, ..., d_sae), where d_sae must be
            a power of 2.
    """
    acts = post_relu_activations.float()
    n_leaves = acts.shape[-1]
    n_samples = acts.numel() // n_leaves
    squared_diff_sum = acts.new_zeros(())
    while acts.shape[-1] > 1:
        left, right = acts[..., 0::2], acts[..., 1::2]
        squared_diff_sum = squared_diff_sum + (left - right).pow(2).sum()
        acts = (left + right) / 2
    return squared_diff_sum / ((n_leaves - 1) * n_samples)


@dataclass
class TreeTopKTrainingSAEConfig(TopKTrainingSAEConfig):
    """
    Configuration class for training a TreeTopKTrainingSAE.

    A TreeTopKTrainingSAE is a standard TopK SAE trained with one extra
    Haar-wavelet proximity loss between the post-ReLU pre-top-k activation
    profiles of sibling atoms (features 2i and 2i+1), organizing the dictionary
    into a fixed binary tree with semantic locality. After training, it is
    saved as an ordinary TopKSAE.

    Args:
        proximity_loss_coefficient (float): Peak weight of the sibling
            proximity loss, applied at the start of training. The paper uses 4
            throughout, the largest start that keeps reconstruction at the
            flat baseline's level.
        proximity_loss_steps (int): Number of training steps over which the
            proximity loss weight is linearly reverse-annealed from
            proximity_loss_coefficient to exactly zero. Set to the total
            number of training steps so the loss is zero at the end of
            training and the final objective is plain reconstruction.
            Values <= 0 disable the loss (plain TopK training).
        k (int): Number of top features to keep active. Inherited from
            TopKTrainingSAEConfig.
        use_sparse_activations (bool): Whether to use sparse tensor
            representations for activations during training. Inherited from
            TopKTrainingSAEConfig.
        aux_loss_coefficient (float): Coefficient for the auxiliary loss that
            encourages dead neurons to learn useful features. Inherited from
            TopKTrainingSAEConfig.
        rescale_acts_by_decoder_norm (bool): Treat the decoder as if it was
            already normalized. Inherited from TopKTrainingSAEConfig.
        decoder_init_norm (float | None): Norm to initialize decoder weights
            to. Inherited from TrainingSAEConfig.
        d_in (int): Input dimension (dimensionality of the activations being
            encoded). Inherited from SAEConfig.
        d_sae (int): SAE latent dimension (number of features in the SAE).
            Must be a power of 2 so atoms pair up as siblings in the binary
            tree. Inherited from SAEConfig.
        dtype (str): Data type for the SAE parameters. Inherited from SAEConfig.
        device (str): Device to place the SAE on. Inherited from SAEConfig.
    """

    proximity_loss_coefficient: float = 4.0
    proximity_loss_steps: int = 0

    @override
    @classmethod
    def architecture(cls) -> str:
        return "tree_topk"


class TreeTopKTrainingSAE(TopKTrainingSAE):
    """
    TopK SAE trained with a binary-tree sibling proximity loss.

    The forward pass, decoder, and sparsity rule are those of a TopK SAE; the
    only addition is a Haar-wavelet proximity loss between the post-ReLU
    pre-top-k activation profiles of sibling atoms, with a weight that is
    reverse-annealed to exactly zero by the end of training.
    TreeTopKTrainingSAEs are therefore saved as ordinary TopKSAEs after
    training.
    """

    cfg: TreeTopKTrainingSAEConfig

    def __init__(
        self, cfg: TreeTopKTrainingSAEConfig, use_error_term: bool = False
    ) -> None:
        super().__init__(cfg, use_error_term)
        _validate_tree_topk_config(cfg)

    def proximity_loss_weight(self, n_training_steps: int) -> float:
        """
        Current weight of the sibling proximity loss.

        Linearly reverse-annealed from proximity_loss_coefficient at step 0 to
        exactly zero at proximity_loss_steps, and exactly zero thereafter.
        """
        if self.cfg.proximity_loss_steps <= 0:
            return 0.0
        return self.cfg.proximity_loss_coefficient * max(
            0.0, 1.0 - n_training_steps / self.cfg.proximity_loss_steps
        )

    @override
    def calculate_aux_loss(
        self,
        step_input: TrainStepInput,
        feature_acts: torch.Tensor,
        hidden_pre: torch.Tensor,
        sae_out: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        losses = super().calculate_aux_loss(
            step_input=step_input,
            feature_acts=feature_acts,
            hidden_pre=hidden_pre,
            sae_out=sae_out,
        )
        # The proximity loss reads the post-ReLU pre-top-k activation profiles
        # (the paper's Eq. 4), which training_forward_pass already passes in as
        # hidden_pre; it does not touch the top-k mask.
        losses["sibling_proximity_loss"] = self.proximity_loss_weight(
            step_input.n_training_steps
        ) * calculate_sibling_proximity_loss(torch.relu(hidden_pre))
        return losses


def _validate_tree_topk_config(cfg: TreeTopKTrainingSAEConfig) -> None:
    if cfg.d_sae < 2 or cfg.d_sae & (cfg.d_sae - 1) != 0:
        raise ValueError(
            "d_sae must be a power of 2 of at least 2 for "
            f"TreeTopKTrainingSAE (atoms are paired as siblings in a fixed "
            f"binary tree), got {cfg.d_sae}."
        )


# The trained SAE is an ordinary TopK SAE, so inference uses TopKSAE directly.
# Importing this module registers the "tree_topk" training architecture, which
# is absent from the default registries in sae_lens.__init__.
register_sae_class("tree_topk", TopKSAE, TopKSAEConfig)
register_sae_training_class("tree_topk", TreeTopKTrainingSAE, TreeTopKTrainingSAEConfig)
