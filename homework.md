# Custom Layer + Training Recipe (PR-Ready)

## Goal

Produce a small, reproducible repository that demonstrates a **custom PyTorch layer** and a **clean training loop**.

---

## Requirements

### Custom Layer
- `layers.py` contains `LearnedAffine` (or a reasonable variant)
- Include a small **sanity test**:
  - Verifies output **shape**
  - Verifies **parameter count**

---

### Training Run
- Train **FashionMNIST** for **3 epochs**
- Loss function:
  - `CrossEntropyLoss` (PyTorch documentation)
- Optimizer:
  - `AdamW` (PyTorch documentation)
- Learning rate scheduler (choose one):
  - `StepLR`
  - `OneCycleLR`
- Follow PyTorch training best practices  
  (PyTorch Training documentation is a good starting point)

---

### Artifacts

#### `metrics.md` (150–250 words)
- What you tried
- What worked
- What you would change next

#### `repro.md`
- Exact commands used to run training
- Random seed used
- Explicitly mention `torch.manual_seed(...)`

---

## Submission
- Submit a **GitHub repository link** on Canvas
- Repository must include:
  - Source code
  - Notes (`metrics.md`, `repro.md`)

---

## Grading Rubric (10 pts)

| Criteria | Description | Points |
|--------|------------|--------|
| Custom layer correct + sanity test included | Correct implementation with validation | 3 |
| Training loop correct + eval uses `eval()` and `no_grad()` | Proper training & evaluation logic | 3 |
| Optimizer + scheduler used correctly and explained briefly | Correct usage with explanation | 2 |
| Repro clarity | Seed, commands, readable notes | 2 |
| **Total** |  | **10** |

---

## Detailed Rubric Breakdown

### Custom Layer Correct + Sanity Test Included
- **3 pts** — Full marks  
- **0 pts** — No marks  

### Training Loop Correct + Eval Uses `eval()` and `no_grad()`
- **3 pts** — Full marks  
- **0 pts** — No marks  

### Optimizer + Scheduler Used Correctly and Explained Briefly
- **3 pts** — Full marks  
- **0 pts** — No marks  

### Repro Clarity (Seed + Commands + Readable Notes)
- **3 pts** — Full marks  
- **0 pts** — No marks  

---

**Total Points: 12**
