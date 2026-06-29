# GDN Optimization Audit - Detailed Findings

## 1. HYPERPARAMETER & OPTIMIZATION AUDIT

### ✅ Optimizer Configuration (config.py - VERIFIED)
- **lr**: 1e-3 ✓ (Correct)
- **betas**: (0.9, 0.99) ✓ (Correct)
- **optimizer**: adam ✓ (Correct)

### ❌ MISSING: Gradient Clipping (train.py)
**Issue**: `_train_epoch()` missing gradient clipping after backward pass
**Location**: train.py, lines 162-163
**Current Code**:
```python
loss.backward()
self.optimizer.step()
```
**Should be**:
```python
loss.backward()
torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
self.optimizer.step()
```

### ✅ Loss Function (train.py - VERIFIED)
- Uses `nn.MSELoss()` ✓ (Correct - pure MSE on predictions vs targets)

### ✅ Early Stopping Logic (train.py - VERIFIED)
- Tracks validation loss ✓
- Patience: 10 epochs ✓
- **However**: No minimum training floor before early stopping allowed
- **Recommendation**: Add minimum of 15 epochs before early stopping can trigger

---

## 2. FEATURE EXTRACTION & ATTENTION DIMENSIONALITY AUDIT

### ✅ Shared Weight Matrix W (forecasting.py, line 46)
- **Current**: `self.W = nn.Linear(window_size, embedding_dim, bias=True)`
- **Expected**: Maps (w) → (d), so W shape is (d, w)
- **Verification**: 
  - Input to W: x of shape (batch_size, N, w)
  - W applied: Wx of shape (batch_size, N, d) ✓
  - Correctly implements W ∈ ℝ^{d×w} ✓

### ❌ Node Feature Representation g_i
**Current**: Line 78-81
```python
embeddings_expanded = embeddings.unsqueeze(0).expand(batch_size, -1, -1)  # (batch_size, N, d)
g = torch.cat([embeddings_expanded, Wx], dim=-1)  # (batch_size, N, 2d)
```
**Analysis**:
- g_i = v_i ⊕ (W * x_i) where v_i has shape d and W*x_i has shape d
- Concatenation produces 2d ✓
- This is correct

### ❌ Attention Parameter Vector Initialization (forecasting.py, line 49)
**Current**: 
```python
self.attention_param = nn.Parameter(torch.Tensor(4 * embedding_dim))
nn.init.xavier_uniform_(self.attention_param.unsqueeze(0)).squeeze(0)
```
**Issue**: Xavier uniform initialization is being applied, but it's a 1D tensor
**Better approach**: Use proper initialization and store it consistently

### ❌ Output Layer Weight Initialization (forecasting.py, line 56-59)
**Current**:
```python
self.output_layer = nn.Sequential(
    nn.Linear(n_sensors * embedding_dim, hidden_dim),
    nn.ReLU(),
    nn.Linear(hidden_dim, n_sensors),
)
```
**Issue**: Default PyTorch initialization (not explicit Xavier uniform)
**Should**: Initialize with Xavier uniform for stable training

### ⚠️ Attention Computation (forecasting.py, line 90)
**Current**:
```python
pi = F.leaky_relu(torch.matmul(g_concat_flat, self.attention_param))
```
**Issue**: Missing negative slope specification for LeakyReLU
**Should be**: `F.leaky_relu(..., negative_slope=0.2)`

---

## 3. ROBUST SCORING & DAMPING AUDIT

### ✅ Robust Normalization (scoring.py, lines 46-50)
- Computes median per sensor ✓
- Computes IQR per sensor ✓
- Adds epsilon (1e-8) for safety ✓

### ✅ Max Aggregation (scoring.py, line 54)
- Uses `np.max(val_a, axis=1)` ✓ (Correct - not average or sum)

### ✅ SMA Smoothing (scoring.py, line 165-170)
- Window size: 5 ✓
- Uses `np.convolve(..., mode='same')` ✓

### ⚠️ Zero-Variance Sensor Handling (scoring.py, line 50)
**Current**:
```python
self.iqr_errors = np.maximum(self.iqr_errors, 1e-8)
```
**Issue**: Epsilon of 1e-8 might be too small
- If a sensor is static (std=0), after dividing by 1e-8, errors get scaled by 1e8
- This creates artificially large anomaly scores for flat sensors
**Recommendation**: Use 1e-6 or 1e-5 instead, and add explicit zero-variance detection

---

## 4. WEIGHT INITIALIZATION AUDIT

### ❌ Sensor Embedding Initialization (embedding.py, line 28)
**Current**:
```python
self.embeddings = nn.Embedding(n_sensors, embedding_dim)
```
**Issue**: Uses default initialization (normal distribution)
**Should**: Initialize with Xavier uniform for consistent gradient flow

### ❌ Output Layer Initialization (forecasting.py, line 56-59)
**Current**: Uses default PyTorch initialization
**Should**: Apply Xavier uniform to all linear layers

### ✅ Attention Parameter (forecasting.py, line 49)
**Current**: Xavier uniform (good, though could be cleaner)

---

## SUMMARY OF ISSUES FOUND

| Issue | File | Line(s) | Severity | Fix |
|-------|------|---------|----------|-----|
| Missing gradient clipping | train.py | 162-163 | **CRITICAL** | Add clip_grad_norm |
| No min training floor | train.py | 92-127 | **HIGH** | Add 15-epoch floor |
| LeakyReLU negative slope not specified | forecasting.py | 90 | MEDIUM | Add negative_slope=0.2 |
| Output layer not explicitly initialized | forecasting.py | 56-59 | MEDIUM | Apply Xavier uniform |
| SensorEmbedding not explicitly initialized | embedding.py | 28 | MEDIUM | Apply Xavier uniform |
| Zero-variance sensor epsilon too small | scoring.py | 50 | MEDIUM | Increase to 1e-5 |

---

## EXPECTED IMPACT

1. **Gradient Clipping**: Prevents embedding explosion, stabilizes training
2. **Min Training Floor**: Allows graph topology to stabilize before early stopping
3. **Weight Initialization**: Ensures consistent gradient flow, faster convergence
4. **LeakyReLU Specification**: Makes attention computation deterministic
5. **Zero-Variance Handling**: Prevents flat sensors from dominating anomaly scores
