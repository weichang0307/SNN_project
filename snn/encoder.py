import torch
import torch.nn as nn


class PoissonEncoder(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, best_mask: torch.Tensor):
        mask = best_mask if best_mask is not None else torch.rand_like(x)
        return mask.le(x).to(x), mask
