"""
GDN API Documentation.
Complete reference for all classes, methods, and functions.

Dataset note:
  - SWaT in this workspace is a 2,000/1,000/1,000 smoke-test subset.
  - Paper target metrics are full-dataset reference values only.

=== MODULE: config.py ===

GLOBAL_CONFIG: Dict[str, Any]
  Global training hyperparameters
  - optimizer: str = "adam"
  - lr: float = 1e-3
  - betas: Tuple[float, float] = (0.9, 0.99)
  - max_epochs: int = 50
  - early_stopping_patience: int = 10
  - window_size: int = 5
  - loss: str = "MSE"

DATASET_CONFIG: Dict[str, Dict[str, Any]]
  Dataset-specific configurations for SWaT and WADI
  Keys: "SWaT", "WADI"
  Each contains: n_features, embedding_dim, topk, hidden_dim, train_samples, etc.

TARGET_METRICS: Dict[str, Dict[str, float]]
  Reference metrics from the paper (full dataset; not directly comparable to the shipped subset)
  Keys: "SWaT", "WADI"

get_dataset_config(dataset_name: str) -> Dict[str, Any]
  Retrieve configuration for a dataset
  Args:
    dataset_name: "SWaT" or "WADI"
  Returns:
    Dictionary with dataset config
  Raises:
    ValueError: If dataset_name not supported

get_global_config() -> Dict[str, Any]
  Retrieve global training configuration
  Returns:
    Copy of GLOBAL_CONFIG

=== MODULE: dataset.py ===

class SensorDataset(Dataset):
  PyTorch Dataset for sliding window sensor data
  
  __init__(features, labels=None, window_size=5)
    Args:
      features: np.ndarray (T, N) - normalized sensor data
      labels: np.ndarray (T,) - anomaly labels (0=normal, 1=anomaly)
      window_size: int - sliding window size w
  
  __len__() -> int
    Returns number of valid sliding windows
  
  __getitem__(idx: int) -> Tuple[Tensor, Tensor, Tensor]
    Returns (x, target, label) for index idx
    x: (N, w) - past w time steps for N sensors
    target: (N,) - current time step values
    label: scalar - anomaly label

load_and_preprocess_data(dataset_name, data_dir, window_size=5, warmup_samples=2160, downsample_interval=10)
  Load CSV data and apply full preprocessing pipeline
  Args:
    dataset_name: "SWaT" or "WADI"
    data_dir: Directory containing train/val/test CSV files
    window_size: Sliding window size (not used in preprocessing)
    warmup_samples: Samples to remove from start (2160)
    downsample_interval: Downsample every N steps (10)
  Returns:
    (train_features, val_features, test_features,
     train_labels, val_labels, test_labels,
     scaler, stats)

create_dataloaders(dataset_name, data_dir, batch_size=64, window_size=5, num_workers=0)
  Create PyTorch DataLoaders for train/val/test
  Args:
    dataset_name: "SWaT" or "WADI"
    data_dir: Directory with CSV files
    batch_size: Batch size
    window_size: Sliding window size
    num_workers: Number of worker processes
  Returns:
    (train_loader, val_loader, test_loader, scaler, stats)

=== MODULE: model/embedding.py ===

class SensorEmbedding(nn.Module):
  Learnable sensor embeddings
  
  __init__(n_sensors: int, embedding_dim: int)
    Args:
      n_sensors: N - number of sensors
      embedding_dim: d - embedding dimension
  
  forward() -> Tensor
    Returns embedding matrix of shape (N, d)

=== MODULE: model/graph.py ===

class GraphStructureLearner(nn.Module):
  Learn sparse directed adjacency matrix from embeddings
  
  __init__(n_sensors: int, topk: int)
    Args:
      n_sensors: N - number of sensors
      topk: k - number of top-k neighbors per sensor
    Raises:
      ValueError: If topk >= n_sensors
  
  forward(embeddings: Tensor) -> Tensor
    Compute adjacency matrix from embeddings
    Args:
      embeddings: (N, d) - sensor embeddings
    Returns:
      A: (N, N) - binary adjacency matrix
    Algorithm:
      1. Normalize embeddings
      2. Compute cosine similarity
      3. Select top-k per sensor
      4. Return binary adjacency (no self-loops)

=== MODULE: model/forecasting.py ===

class GraphAttentionForecaster(nn.Module):
  Graph attention-based forecasting with feature aggregation
  
  __init__(n_sensors, embedding_dim, window_size, hidden_dim)
    Args:
      n_sensors: N - number of sensors
      embedding_dim: d - embedding dimension
      window_size: w - sliding window size
      hidden_dim: hidden layer dimension in FC
  
  forward(x: Tensor, embeddings: Tensor, adjacency: Tensor) -> Tensor
    Args:
      x: (batch_size, N, w) - input features
      embeddings: (N, d) - sensor embeddings
      adjacency: (N, N) - adjacency matrix
    Returns:
      predictions: (batch_size, N) - predicted sensor values
    Algorithm:
      1. Compute Wx for all nodes
      2. Build concatenated features g_i = v_i ⊕ Wx_i
      3. Compute attention scores π(i,j)
      4. Softmax attention coefficients α_{i,j}
      5. Aggregate with attention: z_i = ReLU(Σ α_{i,j} * Wx_j)
      6. Output: FC layers on (v_i ⊙ z_i) concatenations

=== MODULE: model/gdn.py ===

class GDN(nn.Module):
  Full Graph Deviation Network model
  
  __init__(n_sensors, embedding_dim, topk, hidden_dim, window_size)
    Args:
      n_sensors: N - number of sensors
      embedding_dim: d - embedding dimension
      topk: k - top-k neighbors
      hidden_dim: hidden layer dimension
      window_size: w - sliding window size
  
  forward(x: Tensor) -> Tuple[Tensor, Tensor]
    Args:
      x: (batch_size, N, w) - input features
    Returns:
      (predictions, adjacency)
      predictions: (batch_size, N) - sensor predictions
      adjacency: (N, N) - learned adjacency matrix
  
  get_embeddings() -> Tensor
    Returns current embeddings (N, d)
  
  get_adjacency(embeddings=None) -> Tensor
    Returns learned adjacency matrix (N, N)

=== MODULE: scoring.py ===

class GraphDeviationScorer:
  Anomaly scoring and threshold-based detection
  
  __init__(sma_window: int = 5)
    Args:
      sma_window: Window size for Simple Moving Average
  
  fit(val_errors: ndarray) -> None
    Fit scorer on validation errors
    Args:
      val_errors: (T_val, N) - per-sensor errors on validation
    Computes:
      - median_errors: (N,)
      - iqr_errors: (N,)
      - threshold: scalar
  
  score(errors: ndarray) -> Tuple[ndarray, ndarray]
    Compute anomaly scores (before smoothing)
    Args:
      errors: (T, N) - per-sensor errors
    Returns:
      (a, A)
      a: (T, N) - normalized per-sensor scores
      A: (T,) - overall anomaly scores
  
  predict(errors: ndarray) -> ndarray
    Predict binary anomaly labels (with smoothing & thresholding)
    Args:
      errors: (T, N) - per-sensor errors
    Returns:
      labels: (T,) - binary labels (0=normal, 1=anomaly)
  
  get_threshold() -> float
    Returns the fitted anomaly threshold
    Raises:
      RuntimeError: If not fitted

compute_per_sensor_scores(errors, median_errors, iqr_errors) -> ndarray
  Utility function for per-sensor score computation
  Args:
    errors: (T, N)
    median_errors: (N,)
    iqr_errors: (N,)
  Returns:
    a: (T, N) - normalized scores

=== MODULE: train.py ===

class Trainer:
  Training loop with early stopping and checkpointing
  
  __init__(model, optimizer, criterion, device, max_epochs=50, patience=10, checkpoint_dir="./checkpoints")
    Args:
      model: GDN model
      optimizer: torch.optim.Optimizer (Adam)
      criterion: torch.nn.MSELoss
      device: torch.device
      max_epochs: Maximum training epochs
      patience: Early stopping patience
      checkpoint_dir: Directory for checkpoints
  
  train(train_loader, val_loader, verbose=True) -> str
    Execute training loop
    Args:
      train_loader: Training DataLoader
      val_loader: Validation DataLoader
      verbose: Print progress
    Returns:
      Path to best checkpoint
    Algorithm:
      1. For each epoch:
         - Train on the full training set when available
         - Evaluate on validation set
         - Save if validation loss improved
         - Check early stopping condition
      2. Load best checkpoint
      3. Return checkpoint path
  
  get_training_history() -> Tuple[list, list]
    Returns (train_losses, val_losses)

=== MODULE: evaluate.py ===

evaluate(model, test_loader, val_loader, dataset_name, device, verbose=True) -> Dict[str, float]
  Full evaluation pipeline
  Args:
    model: Trained GDN model
    test_loader: Test DataLoader
    val_loader: Validation DataLoader (for scorer calibration)
    dataset_name: "SWaT" or "WADI"
    device: torch.device
    verbose: Print results
  Returns:
    metrics: Dict with 'precision', 'recall', 'f1'
  
  Performs:
  1. Collect validation/test predictions
  2. Fit GraphDeviationScorer on validation
  3. Predict anomalies on test set
  4. Compute Precision/Recall/F1
  5. Print comparison only on full-dataset runs
  6. Show top anomalous sensors

=== MODULE: main.py ===

parse_arguments() -> argparse.Namespace
  Parse CLI arguments
  Options:
    --dataset {SWaT, WADI}
    --data_dir PATH
    --batch_size N
    --mode {train, eval}
    --checkpoint PATH
    --device {cpu, cuda}

get_device(device_arg) -> torch.device
  Select appropriate device
  Args:
    device_arg: None (auto), 'cpu', or 'cuda'
  Returns:
    torch.device instance

set_seeds(seed=42) -> None
  Set all random seeds for reproducibility
  Args:
    seed: Random seed value

main()
  Main entry point
  Parses args, initializes model, trains or evaluates

=== USAGE EXAMPLES ===

Example 1: Train on SWaT
  python main.py --dataset SWaT --data_dir ./data --batch_size 64 --mode train

Example 2: Evaluate checkpoint
  python main.py --dataset WADI --data_dir ./data --mode eval --checkpoint ./checkpoints/WADI/best_model_epoch*.pt

Example 3: Use CPU
  python main.py --dataset SWaT --data_dir ./data --mode train --device cpu

Example 4: Smaller batch size (low memory)
  python main.py --dataset WADI --data_dir ./data --batch_size 16 --mode train

=== TENSOR SHAPES ===

Throughout the codebase:
  - Batch dimension: batch_size (variable)
  - Time steps: T (variable, typically 1000-100000 after preprocessing)
  - Sensors: N (51 for SWaT, 127 for WADI)
  - Embedding dimension: d (64 for SWaT, 128 for WADI)
  - Window size: w (always 5)
  - Top-k neighbors: k (15 for SWaT, 30 for WADI)

Key tensor shapes:
  x (input):           (batch_size, N, w)
  target (output):     (batch_size, N)
  embeddings:          (N, d)
  adjacency:           (N, N)
  prediction:          (batch_size, N)
  errors:              (T, N)
  labels:              (T,)
  anomaly_scores (A):  (T,)

=== HYPERPARAMETER REFERENCE ===

Training:
  lr = 1e-3
  betas = (0.9, 0.99)
  max_epochs = 50
  early_stopping_patience = 10
  loss = MSE

Architecture (SWaT):
  n_sensors = 51
  embedding_dim = 64
  topk = 15
  hidden_dim = 64
  window_size = 5

Architecture (WADI):
  n_sensors = 127
  embedding_dim = 128
  topk = 30
  hidden_dim = 128
  window_size = 5

Preprocessing:
  warmup_samples = 2160
  downsample_interval = 10

Scoring:
  sma_window = 5
  threshold = max(A_smooth on validation)

=== ERROR MESSAGES ===

"Unknown dataset: {name}"
  Solution: Use --dataset SWaT or --dataset WADI

"Checkpoint not found"
  Solution: Provide valid path to checkpoint file

"CUDA out of memory"
  Solution: Reduce --batch_size

"Column count mismatch"
  Solution: Ensure all CSV files have same number of columns

"Label is not 0 or 1"
  Solution: Check label column, ensure binary classification
"""
