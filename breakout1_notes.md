## https://github.com/ligeralde/aise_w16d2_nn_engineering
## https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.StepLR.html
## https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html
## 
## 

# LearnedAffine Layer Notes

## 1. Input Shape → Output Shape

- **Input:** `(batch_size, dim)`
- **Output:** `(batch_size, dim)`

The layer performs elementwise scaling and shifting, so the shape is unchanged.

---

## 2. Number of Parameters

- **gamma:** `dim` parameters  
- **beta:** `dim` parameters  

**Total parameters:** `2 × dim`

**Example:**  
If `dim = 256`, the layer has **512** learnable parameters.

---

## 3. One Way This Could Fail

If the input tensor’s second dimension does not match `dim`, broadcasting will fail and raise a shape mismatch error.

**Example failure:**
- Layer initialized with `dim = 256`
- Input shape is `(batch_size, 128)`
