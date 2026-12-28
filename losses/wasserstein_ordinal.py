"""Pixelwise 1-Wasserstein distance on ordered severity classes."""
import torch
from torch import nn


class SpatialWassersteinOrdinalLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("cost_matrix", torch.tensor([[0., 1., 2.], [1., 0., 1.], [2., 1., 0.]]))

    def forward(self, probabilities, target, valid):
        # For a point-mass target, W1 = sum_c p(c) * |c - y| exactly.
        # Spatial means computed per co-registered pixel, not spatial transport.
        p = probabilities.float().permute(0, 2, 3, 1)[valid]
        if p.shape[0] == 0:
            return probabilities.sum() * 0.0
        costs = self.cost_matrix[target[valid]]
        return (p * costs).sum(1).mean()
