#CLASS LearnedAffineLayer
#    PARAMETERS:
#        gamma : vector of length dim, initialized to all ones
#        beta  : vector of length dim, initialized to all zeros

#    METHOD initialize(dim):
#        gamma ← ones(dim)
#        beta ← zeros(dim)

#    METHOD forward(x):
#        # x has shape (batch_size, dim)
#        # gamma and beta are broadcast across the batch
#        y ← x * gamma + beta
#        RETURN y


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
    assert y.shape == None ### fill in the shape of y ###
    assert sum(p.numel() for p in layer.parameters()) == None ### fill in the number of parameters ###

