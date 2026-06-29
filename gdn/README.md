"""
Graph Deviation Network (GDN) - Comprehensive Documentation

This implementation reproduces the GDN architecture from:
"Graph Neural Network-Based Anomaly Detection in Multivariate Time Series"
Deng & Hooi, AAAI 2021

Dataset note:
- The shipped SWaT files are a 2,000/1,000/1,000 smoke-test subset.
- Full-dataset paper targets are reference values only and are not directly comparable here.

=== PROJECT STRUCTURE ===

gdn/
├── config.py              # Global and dataset-specific hyperparameters
├── dataset.py             # Data loading, preprocessing, sliding window
├── model/
│   ├── __init__.py        # Package exports
│   ├── embedding.py       # Sensor Embedding module (N × d trainable embeddings)
│   ├── graph.py           # Graph Structure Learning (sparse adjacency matrix)
│   ├── forecasting.py     # Graph Attention-Based Forecasting module
│   └── gdn.py             # Full GDN model composition
├── scoring.py             # Graph Deviation Scoring (inference-time anomaly detection)
├── train.py               # Training loop with early stopping & checkpointing
├── evaluate.py            # Evaluation: Precision, Recall, F1-Score
├── main.py                # CLI entry point
└── README.md              # This file

=== HYPERPARAMETERS ===

Global (all datasets):
  - Optimizer: Adam
  - Learning rate: 1e-3
  - Betas: (0.9, 0.99)
  - Max epochs: 50
  - Early stopping patience: 10
  - Window size: 5 (sliding window)
  - Loss: MSE

SWaT-specific:
  - # Features: 51
  - Embedding dim (d): 64
  - Top-k neighbors (k): 15
  - Hidden dim: 64
  - Warmup samples: 2160
  - Downsample interval: 10 seconds

WADI-specific:
  - # Features: 127
  - Embedding dim (d): 128
  - Top-k neighbors (k): 30
  - Hidden dim: 128
  - Warmup samples: 2160
  - Downsample interval: 10 seconds

Target metrics:
  - SWaT: Precision ≥ 99.35%, Recall ≥ 68.12%, F1 ≥ 0.81 (full-dataset reference)
  - WADI: Precision ≥ 97.50%, Recall ≥ 40.19%, F1 ≥ 0.57 (full-dataset reference)

=== COMPONENT DESCRIPTIONS ===

1. SENSOR EMBEDDING (model/embedding.py)
   - Trainable parameter matrix: (N, d)
   - Initialized via PyTorch's default nn.Embedding initialization
   - Updated during backpropagation along with other parameters

2. GRAPH STRUCTURE LEARNING (model/graph.py)
   - Computes normalized dot-product similarity between embeddings
   - Selects top-k most similar neighbors for each sensor
   - Outputs binary adjacency matrix: A ∈ {0,1}^{N×N}
   - Self-loops excluded

3. GRAPH ATTENTION-BASED FORECASTING (model/forecasting.py)
   - Feature extraction: Linear layer W ∈ R^{d×w} + ReLU aggregation
   - Attention mechanism: Computes α_{i,j} using concatenated features
   - Output layer: Stacked FC with hidden_dim neurons → N predictions
   - Key innovation: Combines embedding and learned graph structure

4. GRAPH DEVIATION SCORING (scoring.py)
   - Per-sensor error: Err_i(t) = |s_i(t) - ŝ_i(t)|
   - Robust normalization: (Err - median) / IQR (computed on validation set)
   - Overall score: max over all sensors
   - Smoothing: Simple Moving Average with configurable window
   - Thresholding: Based on maximum score on validation set

=== DATA PREPROCESSING ===

1. Load CSV files (train, validation, test splits)
2. Remove first 2160 samples (warmup period) from all splits
3. Downsample: median aggregation over 10-second windows
4. Normalize: StandardScaler fitted on training data only
5. Create sliding windows: past w=5 steps as input, current step as target
6. Return (features, labels) tuples for all splits

=== USAGE ===

Training:
  python main.py --dataset SWaT --data_dir ./data --batch_size 64 --mode train

Evaluation:
  python main.py --dataset SWaT --data_dir ./data --mode eval --checkpoint ./checkpoints/SWaT/best_model_epoch*.pt

Options:
  --dataset {SWaT, WADI}    Dataset to train on
  --data_dir PATH           Directory containing train/val/test CSV files
  --batch_size N            Batch size (default: 64)
  --mode {train, eval}      Train or evaluate (default: train)
  --checkpoint PATH         Path to checkpoint for eval mode
  --device {cpu, cuda}      Device to use (default: auto-select)

=== DATA FORMAT ===

Expected CSV format (all splits):
  - Columns 0 to (N-2): Sensor values (float)
  - Column (N-1): Label (0=normal, 1=anomaly, integer)
  - First row: Header
  - All rows after header: Data

Example for SWaT (51 features + 1 label = 52 columns):
  sensor_0, sensor_1, ..., sensor_50, label
  0.123,    0.456,    ..., 0.789,     0
  ...

=== KEY DESIGN DECISIONS ===

1. Modular Architecture
   - Each component (embedding, graph, forecasting) is independent
   - GDN composes all components
   - Easy to test and debug each module

2. Graph Learning
   - Differentiable top-k selection preserves gradient flow
   - Normalized dot-product ensures similarity is bounded [-1, 1]
   - No prior knowledge assumed (except top-k value)

3. Attention Mechanism
   - LeakyReLU for non-linearity
   - Softmax over valid neighbors (including self)
   - Parameters updated jointly via backpropagation

4. Robust Scoring
   - Uses median and IQR instead of mean/std (robust to outliers)
   - SMA smoothing reduces false positives
   - Threshold set on validation set (prevents overfitting to test set)

5. Training
   - Early stopping with patience=10
   - Best model saved and reloaded before evaluation
   - Separate validation set for hyperparameter tuning

=== REPRODUCIBILITY ===

- All random seeds fixed at the start of main.py (seed=42)
- Deterministic CUDA operations enabled
- Seeds set for: torch, torch.cuda, numpy, random
- Results should be reproducible across runs on same hardware

=== DEPENDENCIES ===

Required:
  - torch >= 1.9.0
  - numpy
  - pandas
  - scikit-learn

Optional:
  - torch_geometric (for future GNN extensions)

Install:
  pip install torch numpy pandas scikit-learn

=== PERFORMANCE CONSIDERATIONS ===

- Model size: ~100K-200K parameters for typical datasets
- Training time: ~10-30 minutes per dataset on single GPU (RTX 2080Ti)
- Memory usage: ~1-2GB during training
- Inference: ~500-1000 samples/second on GPU

=== KNOWN LIMITATIONS & FUTURE WORK ===

1. Single-node graph structure (no multi-hop message passing yet)
2. Attention only uses node embeddings and local features
3. No temporal modeling beyond sliding window
4. Graph is recomputed at each forward pass (could cache)
5. No handling of missing values or asynchronous sensors

=== PAPER REFERENCE ===

Deng & Hooi (AAAI 2021) - "Graph Neural Network-Based Anomaly Detection 
in Multivariate Time Series"

Key contributions:
  - Graph structure learning from embeddings
  - Attention-based feature aggregation
  - Graph deviation scoring for anomaly detection
  - Evaluations on SWaT and WADI datasets achieving SOTA results

=== IMPLEMENTATION NOTES ===

1. All equations referenced to Section 3 (GDN Architecture) and Section 4 (Scoring)
2. Docstrings include equation references for easy cross-checking with paper
3. Type hints throughout for clarity and IDE support
4. Shape annotations on all tensor operations
5. No external GNN libraries used (pure PyTorch for clarity)

=== TROUBLESHOOTING ===

Problem: "CUDA out of memory"
Solution: Reduce batch_size (--batch_size 32 or 16)

Problem: "Early stopping triggered too early"
Solution: Increase patience (modify early_stopping_patience in config.py)

Problem: "Low F1-score"
Solution: Check data normalization, verify CSV format, ensure enough training data

Problem: "NaN in loss"
Solution: Check for invalid features, scale data properly, reduce learning rate
"""
