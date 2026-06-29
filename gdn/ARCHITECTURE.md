"""
GDN Code Architecture & Data Flow Guide

This document explains how data flows through the GDN system and how
the different components interact.

=== OVERALL ARCHITECTURE ===

┌─────────────────────────────────────────────────────────────────┐
│                        GDN SYSTEM OVERVIEW                      │
└─────────────────────────────────────────────────────────────────┘

                            ┌─────────────┐
                            │   Raw Data  │
                            │  CSV Files  │
                            └──────┬──────┘
                                   │
                                   ▼
                    ┌─────────────────────────────┐
                    │   dataset.py                │
                    │ ┌─────────────────────────┐ │
                    │ │ load_and_preprocess()   │ │
                    │ │  1. Load CSV            │ │
                    │ │  2. Warmup removal      │ │
                    │ │  3. Downsampling        │ │
                    │ │  4. Normalization       │ │
                    │ │  5. Sliding window      │ │
                    │ └─────────────────────────┘ │
                    └──────────┬──────────────────┘
                               │
              ┌────────────────┼────────────────┐
              ▼                ▼                ▼
    ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
    │ Train Loader │  │ Val Loader   │  │ Test Loader  │
    └──────┬───────┘  └──────┬───────┘  └──────┬───────┘
           │                 │                 │
           └─────────────────┼─────────────────┘
                             │
                             ▼
                    ┌─────────────────────────────┐
                    │   train.py                  │
                    │ ┌─────────────────────────┐ │
                    │ │ Trainer.train()         │ │
                    │ │                         │ │
                    │ │ For each epoch:         │ │
                    │ │  - forward pass         │ │
                    │ │  - compute MSE loss     │ │
                    │ │  - backward pass        │ │
                    │ │  - optimizer.step()     │ │
                    │ │  - validation check     │ │
                    │ │  - early stopping       │ │
                    │ │  - checkpoint saving    │ │
                    │ └─────────────────────────┘ │
                    └──────────┬──────────────────┘
                               │
                               ▼
                    ┌─────────────────────────────┐
                    │ Trained Model Checkpoint    │
                    │  (best_model_epoch*.pt)     │
                    └──────────┬──────────────────┘
                               │
                               ▼
                    ┌─────────────────────────────┐
                    │   evaluate.py               │
                    │ ┌─────────────────────────┐ │
                    │ │ evaluate()              │ │
                    │ │  1. Collect predictions │ │
                    │ │  2. Fit scorer          │ │
                    │ │  3. Predict labels      │ │
                    │ │  4. Compute metrics     │ │
                    │ │  5. Print results       │ │
                    │ └─────────────────────────┘ │
                    └──────────┬──────────────────┘
                               │
                               ▼
                    ┌─────────────────────────────┐
                    │ Results & Metrics           │
                    │  Precision, Recall, F1      │
                    └─────────────────────────────┘

=== GDN MODEL ARCHITECTURE ===

Input: x ∈ R^{batch_size × N × w}
  where N = number of sensors
        w = window size (5)

┌──────────────────────────────────────────────────────────────────┐
│                        GDN MODEL                                  │
│                                                                   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ 1. SENSOR EMBEDDING                                     │   │
│  │    SensorEmbedding()                                     │   │
│  │    ↓                                                     │   │
│  │    embeddings ∈ R^{N × d}                               │   │
│  │    (d = 64 for SWaT, 128 for WADI)                      │   │
│  └──────────────────┬───────────────────────────────────────┘   │
│                     │                                            │
│  ┌──────────────────▼───────────────────────────────────────┐   │
│  │ 2. GRAPH STRUCTURE LEARNING                             │   │
│  │    GraphStructureLearner()                               │   │
│  │    ↓                                                     │   │
│  │    1. Normalize embeddings                              │   │
│  │    2. Compute cosine similarity                         │   │
│  │    3. Select top-k neighbors per sensor                 │   │
│  │    4. Create binary adjacency matrix                    │   │
│  │    ↓                                                     │   │
│  │    adjacency ∈ {0,1}^{N × N}                            │   │
│  │    (k = 15 for SWaT, 30 for WADI)                       │   │
│  └──────────────────┬───────────────────────────────────────┘   │
│                     │                                            │
│  ┌──────────────────▼───────────────────────────────────────┐   │
│  │ 3. GRAPH ATTENTION-BASED FORECASTING                    │   │
│  │    GraphAttentionForecaster(x, embeddings, adj)          │   │
│  │    ↓                                                     │   │
│  │    A. Feature Extraction                                │   │
│  │       - Apply W to input: W·x                           │   │
│  │       - Create node features: g_i = v_i ⊕ Wx_i         │   │
│  │    ↓                                                     │   │
│  │    B. Attention Computation                             │   │
│  │       - Compute π(i,j) = LeakyReLU(a^T·(g_i ⊕ g_j))    │   │
│  │       - Apply softmax over N(i)∪{i}                     │   │
│  │       - Get α_{i,j} attention weights                   │   │
│  │    ↓                                                     │   │
│  │    C. Aggregation                                       │   │
│  │       - z_i = ReLU(Σ α_{i,j}·W·x_j)                    │   │
│  │    ↓                                                     │   │
│  │    D. Output Layer                                      │   │
│  │       - Multiply: z_i ⊙ v_i                            │   │
│  │       - Concatenate all N vectors                       │   │
│  │       - Pass through FC layers                          │   │
│  │    ↓                                                     │   │
│  │    predictions ∈ R^{batch_size × N}                     │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                   │
└──────────────────────────────────────────────────────────────────┘

Output: predictions ∈ R^{batch_size × N}

=== TRAINING DATA FLOW ===

Train Loop (train.py):
┌────────────────────────────────────────────────────┐
│ For each epoch:                                    │
│                                                    │
│ Forward Pass:                                      │
│   x (batch)  ──→ GDN.forward(x)                    │
│                   ├─ SensorEmbedding()             │
│                   ├─ GraphStructureLearner()       │
│                   └─ GraphAttentionForecaster()    │
│              ──→ predictions (batch_size, N)       │
│                                                    │
│ Loss Computation:                                  │
│   predictions & target ──→ MSELoss()               │
│                        ──→ loss (scalar)           │
│                                                    │
│ Backward Pass:                                     │
│   loss ──→ loss.backward()                         │
│         ──→ gradients on all parameters            │
│                                                    │
│ Optimization:                                      │
│   optimizer.step() (Adam)                          │
│   ├─ Update embeddings                            │
│   ├─ Update W matrix                              │
│   ├─ Update attention parameter a                 │
│   └─ Update FC layer weights                      │
│                                                    │
│ Validation:                                        │
│   val_loader ──→ model.eval()                      │
│               ──→ compute val_loss                 │
│               ──→ check early stopping             │
│               ──→ save checkpoint if improved      │
│                                                    │
└────────────────────────────────────────────────────┘

=== INFERENCE & SCORING FLOW ===

Inference (evaluate.py):
┌────────────────────────────────────────────────────┐
│ Validation Phase (for scorer calibration):         │
│                                                    │
│  val_loader ──→ model.eval()                       │
│              ──→ val_predictions                   │
│              ──→ compute val_errors                │
│                  Err_i = |target_i - pred_i|      │
│                                                    │
│ GraphDeviationScorer.fit(val_errors):              │
│   Compute: median_errors, iqr_errors              │
│   Compute: threshold = max(A_smooth on val)        │
│                                                    │
└────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────┐
│ Test Phase (anomaly detection):                    │
│                                                    │
│  test_loader ──→ model.eval()                      │
│              ──→ test_predictions                  │
│              ──→ compute test_errors               │
│                  Err_i = |target_i - pred_i|      │
│                                                    │
│ Step 1: Per-sensor normalization                   │
│   a_i = (Err_i - median_i) / iqr_i                │
│                                                    │
│ Step 2: Overall anomaly score                      │
│   A(t) = max_i a_i(t)                             │
│                                                    │
│ Step 3: Smoothing (SMA window=5)                   │
│   A_smooth(t) = SMA(A(t))                          │
│                                                    │
│ Step 4: Thresholding                               │
│   label(t) = 1 if A_smooth(t) > threshold else 0  │
│                                                    │
│ Step 5: Compute metrics                            │
│   Precision, Recall, F1                            │
│   (using sklearn.metrics)                          │
│                                                    │
└────────────────────────────────────────────────────┘

=== COMPONENT INTERACTION DIAGRAM ===

                    ┌─────────────────┐
                    │  Input Batch    │
                    │   (B, N, w)     │
                    └────────┬────────┘
                             │
                    ┌────────▼────────┐
                    │ Sensor          │
                    │ Embedding       │ ←── Trainable embeddings (N, d)
                    │ Module          │
                    └────────┬────────┘
                             │ embeddings
                             │ (N, d)
                    ┌────────▼──────────────┐
                    │ Graph Structure       │
                    │ Learning Module       │ ←── Learns adjacency from embeddings
                    └────────┬──────────────┘
                             │ adjacency
                             │ (N, N)
                             │
        ┌────────────────────┼────────────────────┐
        │                    │                    │
        │         (embeddings passed)    (adjacency passed)
        │                    │                    │
        ▼                    ▼                    ▼
    ┌────────┐    ┌────────────────────────────────┐
    │ Input  │    │ Graph Attention Forecaster      │
    │ (B,N,w)│    │ ├─ Feature Extraction (W)       │
    └────┬───┘    │ ├─ Attention Mechanism (a)      │
         │        │ ├─ Aggregation                  │
         └───────→│ └─ Output Layers (FC)           │
                  │                                 │
                  │ Computes:                       │
                  │ - Wx for all nodes              │
                  │ - g_i = v_i ⊕ Wx_i             │
                  │ - α_{i,j} attention weights     │
                  │ - z_i aggregated features       │
                  │ - z_i ⊙ v_i element-wise mult  │
                  │ - ŝ(t) final prediction         │
                  └────────┬─────────────────────────┘
                           │ predictions
                           │ (B, N)
                           ▼
                  ┌────────────────────┐
                  │  Loss Computation  │
                  │     (MSELoss)      │
                  └────────┬───────────┘
                           │ loss
                           │ (scalar)
                           ▼
              [Training: backward pass & optimizer.step()]
              [Inference: compute errors & anomaly scores]

=== KEY MATRICES & THEIR ROLES ===

Input Features:
  x ∈ R^{batch_size × N × w}
  - Each sensor has w past time steps
  - N sensors total
  - batch_size samples

Sensor Embeddings:
  v ∈ R^{N × d}
  - N embedding vectors
  - Each dimension d
  - Learned during training
  - Used for graph learning and attention

Feature Weight Matrix:
  W ∈ R^{d × w}
  - Shared across all sensors
  - Maps w-dimensional window to d-dimensional space
  - Learned during training

Attention Parameters:
  a ∈ R^{4d}
  - Learned vector for attention computation
  - Used in π(i,j) = a^T·(g_i ⊕ g_j)
  - Updated via backpropagation

Adjacency Matrix:
  A ∈ {0,1}^{N × N}
  - Binary, directed graph
  - Learned from embeddings
  - A[i,j] = 1 if j is neighbor of i
  - No self-loops (A[i,i] = 0)

Attention Matrix:
  α ∈ R^{batch_size × N × N}
  - Attention coefficients
  - Per-batch, per-pair
  - Softmax normalized over valid neighbors
  - Used to weight neighbor contributions

=== MEMORY & COMPUTATIONAL FLOW ===

Training per batch:
  1. Load batch (x, target) from DataLoader
  2. Forward pass through GDN
  3. Compute MSE loss
  4. Backward through all modules
  5. Update parameters (embeddings, W, a, FC layers)

Inference per batch:
  1. Load batch (x, target) from DataLoader
  2. Forward pass through GDN (no gradients)
  3. Compute prediction errors
  4. Score errors using GraphDeviationScorer

=== GRADIENT FLOW ===

During training, gradients flow backward through:

loss ──→ predictions ──→ FC output layers
           ──→ z_i ⊙ v_i (element-wise multiply)
           ──→ z_i (aggregated via attention)
           ──→ α_{i,j} (softmax attention)
           ──→ π(i,j) (LeakyReLU)
           ──→ a^T·(g_i ⊕ g_j) (concatenation)
           ──→ g_i, g_j (features)
           ──→ W·x_i (linear transformation)
           ──→ v_i (embeddings)

This ensures all parameters (embeddings, W, a, FC) are updated jointly!

=== REPRODUCIBILITY & SEEDING ===

set_seeds(42) sets:
  1. torch.manual_seed(42)
     - PyTorch CPU random number generator
  2. torch.cuda.manual_seed_all(42)
     - PyTorch GPU random number generator
  3. numpy.random.seed(42)
     - NumPy random number generator
  4. random.seed(42)
     - Python built-in random module
  5. torch.backends.cudnn.deterministic = True
     - CUDA determinstic mode

This ensures identical results across runs!

=== ERROR HANDLING & EDGE CASES ===

Division by zero prevention:
  - σ̃_i ← max(σ̃_i, 1e-8) in scoring

NaN detection:
  - Check embeddings normalization (1e-8 epsilon)
  - Check IQR computation (1e-8 epsilon)

Device compatibility:
  - Check torch.cuda.is_available()
  - Move model and tensors to device
  - Support both CPU and GPU

=== SUMMARY ===

The GDN system flows as follows:

  Data ──→ Preprocessing ──→ DataLoaders
           ──→ Training ──→ Model Updates ──→ Checkpoints
           ──→ Evaluation ──→ Scoring ──→ Metrics

Each component is modular and testable independently.
Gradients flow through all learnable parameters.
Results are reproducible via seed fixing.
"""
