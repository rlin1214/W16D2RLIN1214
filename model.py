import torch.nn as nn
from layers import LearnedAffine

class FashionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.affine = LearnedAffine(28 * 28)
        self.fc = nn.Linear(28 * 28, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = self.affine(x)
        x = self.fc(x)
        return x