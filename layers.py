import torch
import torch.nn as nn

class LearnedAffine(nn.Module):
    """
    Simple custom layer: y = x * gamma + beta
    Useful for demonstrating nn.Parameter + broadcasting.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        # x shape: (batch, dim)
        return x * self.gamma + self.beta

def test_learned_affine():
    layer = LearnedAffine(dim=8)
    x = torch.randn(4, 8)
    y = layer(x)
    assert y.shape == (4, 8)
    assert sum(p.numel() for p in layer.parameters()) == 16

