"""Haar-wavelet sibling proximity over the dictionary-index binary tree.

Adapted from "HaarSAE: A Concept Is a Neighbourhood, Not an Atom"
(https://arxiv.org/abs/2612.07792). Atoms of a flat top-k SAE dictionary are
identified with the leaves of a fixed binary tree over the latent index axis,
and a single proximity loss between the post-activation profiles of sibling
subtrees is added during training. The weight of this loss is reverse-annealed
to exactly zero, so the final training objective is plain reconstruction and
the forward pass, sparsity rule and inference behaviour are unchanged.
"""

import torch


def tree_proximity_weight(n_training_steps: int, anneal_steps: int) -> float:
    """
    Reverse-annealing schedule for the sibling-proximity loss weight.

    The weight decays linearly from 1.0 at step 0 to 0.0 at anneal_steps, and
    stays exactly 0.0 afterwards, so late training optimizes plain
    reconstruction only.

    Args:
        n_training_steps (int): Current training step.
        anneal_steps (int): Step at which the weight reaches exactly zero.
    """
    if n_training_steps >= anneal_steps:
        return 0.0
    return 1.0 - n_training_steps / anneal_steps


def haar_sibling_proximity_loss(activations: torch.Tensor) -> torch.Tensor:
    """
    Haar-wavelet proximity loss between sibling subtrees of the dictionary tree.

    Treats atom i as leaf i of a fixed binary tree over the latent index axis.
    The profile of a leaf is its activation vector over the batch, profiles
    propagate to parents by pair-averaging, and the loss sums the squared
    distances between the profiles of sibling nodes at every tree level (the
    discrete Haar-wavelet energy of the profile matrix), normalized by
    (num_features - 1) * batch_size so it is comparable across dictionary
    widths. Minimizing it pulls sibling profiles together, which encourages
    nearby atoms to co-activate on related concepts. When num_features is not
    a power of two, atoms without a full sibling at a level are excluded from
    that level.

    Args:
        activations (torch.Tensor): Post-ReLU, pre-top-k activations of shape
            (batch_size, num_features). Sparse tensors are densified.
    """
    if activations.is_sparse:
        activations = activations.to_dense()
    batch_size, num_features = activations.shape
    energy = activations.new_zeros(())
    profiles = activations
    while profiles.shape[1] >= 2:
        width = profiles.shape[1] - profiles.shape[1] % 2
        pairs = profiles[:, :width].reshape(batch_size, width // 2, 2)
        energy = energy + (pairs[..., 0] - pairs[..., 1]).pow(2).sum()
        profiles = 0.5 * (pairs[..., 0] + pairs[..., 1])
    return energy / ((num_features - 1) * batch_size)
