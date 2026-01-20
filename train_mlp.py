# train_mlp.py
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR
from torchvision.datasets import FashionMNIST
from torchvision import transforms
from torch.utils.data import DataLoader
from layers import LearnedAffine  # your custom layer

# -----------------------
# Device
# -----------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------
# Data
# -----------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_ds = FashionMNIST(root="data", train=True, download=True, transform=transform)
test_ds  = FashionMNIST(root="data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
test_loader  = DataLoader(test_ds, batch_size=256, shuffle=False)

# -----------------------
# Model
# -----------------------
class MLPWithAffine(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28*28, 256),
            nn.ReLU(),
            LearnedAffine(256),
            nn.Dropout(0.2),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        return self.net(x)

# -----------------------
# Training loop
# -----------------------
def train_model(model, train_loader, test_loader, optimizer, scheduler=None, epochs=2):
    model.to(device)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x.size(0)

        if scheduler is not None:
            scheduler.step()

        train_loss = running_loss / len(train_loader.dataset)

        # Evaluate
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                pred = out.argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        test_acc = correct / total

        print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, Test Acc: {test_acc:.4f}")

    return train_loss, test_acc

# -----------------------
# Config A: AdamW fixed LR
# -----------------------
print("\n--- Config A: AdamW, fixed LR ---")
model_a = MLPWithAffine()
optimizer_a = AdamW(model_a.parameters(), lr=1e-3)
train_loss_a, test_acc_a = train_model(model_a, train_loader, test_loader, optimizer_a)

# -----------------------
# Config B: AdamW + StepLR
# -----------------------
print("\n--- Config B: AdamW + StepLR ---")
model_b = MLPWithAffine()
optimizer_b = AdamW(model_b.parameters(), lr=1e-3)
scheduler_b = StepLR(optimizer_b, step_size=1, gamma=0.5)
train_loss_b, test_acc_b = train_model(model_b, train_loader, test_loader, optimizer_b, scheduler_b)

# -----------------------
# Summary
# -----------------------
print("\n--- Summary ---")
print(f"Config A - Final Train Loss: {train_loss_a:.4f}, Final Test Acc: {test_acc_a:.4f}")
print(f"Config B - Final Train Loss: {train_loss_b:.4f}, Final Test Acc: {test_acc_b:.4f}")
