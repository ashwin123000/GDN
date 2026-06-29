"""
Dataset module for GDN.
Handles data loading, preprocessing, normalization, and sliding window creation.
Reference: Deng & Hooi, AAAI 2021
"""

import os
from pathlib import Path
from typing import Tuple, Dict, Optional
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler


class SensorDataset(Dataset):
    """
    PyTorch Dataset for sensor time series data with sliding window.
    
    Implements:
    - Input: x(t) ∈ R^{N×w} = [s(t-w), s(t-w+1), ..., s(t-1)] (past w time steps)
    - Target: s(t) ∈ R^N (current time step sensor values)
    - Label: 1 if time tick is anomalous, 0 otherwise
    """
    
    def __init__(
        self,
        features: np.ndarray,
        labels: Optional[np.ndarray] = None,
        window_size: int = 5,
    ):
        """
        Initialize the dataset.
        
        Args:
            features: Normalized sensor data of shape (T, N) where T=time steps, N=number of sensors
            labels: Anomaly labels of shape (T,), optional (None for train set)
            window_size: w - number of past time steps to use as input (default: 5)
        """
        self.features = features  # (T, N)
        self.labels = labels if labels is not None else np.zeros(len(features))
        self.window_size = window_size
        
        # Sliding window: valid indices start from window_size
        self.valid_indices = np.arange(self.window_size, len(self.features))
    
    def __len__(self) -> int:
        """Return number of valid sliding windows."""
        return len(self.valid_indices)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get a sliding window sample.
        
        Returns:
            x: Input window of shape (N, w) - past w time steps for N sensors
            target: Target values of shape (N,) - current time step for all sensors
            label: Anomaly label (scalar, 0 or 1)
        """
        time_idx = self.valid_indices[idx]
        
        # Input: sliding window from (t-w) to (t-1)
        x = self.features[time_idx - self.window_size:time_idx]  # (w, N)
        x = x.T  # (N, w)
        
        # Target: current time step
        target = self.features[time_idx]  # (N,)
        
        # Label: anomaly at current time step
        label = self.labels[time_idx]
        
        return (
            torch.FloatTensor(x),
            torch.FloatTensor(target),
            torch.LongTensor([label]).squeeze(),
        )


def load_and_preprocess_data(
    dataset_name: str,
    data_dir: str,
    window_size: int = 5,
    warmup_samples: int = 0,
    downsample_interval: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, 
           MinMaxScaler, Dict[str, np.ndarray]]:
    """
    Load raw CSV data, apply preprocessing, and return normalized splits.
    
    Preprocessing steps:
    1. Load CSV files (train.csv, val.csv, test.csv)
    2. Remove first warmup_samples (2160) rows
    3. Downsample: take median of values every downsample_interval steps
    4. Normalize using statistics from training split only (MinMaxScaler: [0, 1] feature range)
    
    Args:
        dataset_name: 'SWaT' or 'WADI'
        data_dir: Directory containing train.csv, val.csv, test.csv
        window_size: Sliding window size (not used in preprocessing, only returned for reference)
        warmup_samples: Number of initial samples to discard (2160 for both SWaT and WADI)
        downsample_interval: Downsample by taking median every N steps (10 seconds)
    
    Returns:
        Tuple of (train_features, val_features, test_features,
                  train_labels, val_labels, test_labels,
                  scaler, stats_dict)
    """
    
    # Construct file paths using pathlib.Path for robust cross-platform path handling
    data_path = Path(data_dir).resolve()  # Resolve to absolute path
    
    train_file = data_path / f"{dataset_name}_train.csv"
    val_file = data_path / f"{dataset_name}_val.csv"
    test_file = data_path / f"{dataset_name}_test.csv"
    
    print(f"\n[GDN Dataset] Loading {dataset_name} from {data_path}")
    
    # Load CSV files
    train_data = pd.read_csv(train_file)
    val_data = pd.read_csv(val_file)
    test_data = pd.read_csv(test_file)
    
    # Extract features and labels
    # Assume last column is the label (0=normal, 1=anomaly), rest are sensor features
    train_features = train_data.iloc[:, :-1].values.astype(np.float32)  # (T_train, N)
    train_labels = train_data.iloc[:, -1].values.astype(np.int64)      # (T_train,)
    
    val_features = val_data.iloc[:, :-1].values.astype(np.float32)
    val_labels = val_data.iloc[:, -1].values.astype(np.int64)
    
    test_features = test_data.iloc[:, :-1].values.astype(np.float32)
    test_labels = test_data.iloc[:, -1].values.astype(np.int64)
    
    print(f"  Before preprocessing: train {train_features.shape}, val {val_features.shape}, test {test_features.shape}")
    
    # Step 1: Remove the initialization burn-in from every split.
    # SWaT/WADI start with an unstable period; keeping these samples distorts scaling
    # and produces inflated early anomaly scores.
    if warmup_samples > 0:
        train_features = train_features[min(warmup_samples, len(train_features)) :]
        train_labels = train_labels[min(warmup_samples, len(train_labels)) :]
        val_features = val_features[min(warmup_samples, len(val_features)) :]
        val_labels = val_labels[min(warmup_samples, len(val_labels)) :]
        test_features = test_features[min(warmup_samples, len(test_features)) :]
        test_labels = test_labels[min(warmup_samples, len(test_labels)) :]
    
    print(f"  After warmup removal: train {train_features.shape}, val {val_features.shape}, test {test_features.shape}")
    
    # Step 2: Downsample using median aggregation
    if downsample_interval > 1 and len(train_features) >= downsample_interval:
        train_features, train_labels = _downsample_data(train_features, train_labels, downsample_interval)
        val_features,   val_labels   = _downsample_data(val_features,   val_labels,   downsample_interval)
        test_features,  test_labels  = _downsample_data(test_features,  test_labels,  downsample_interval)
    
    print(f"  After downsampling: train {train_features.shape}, val {val_features.shape}, test {test_features.shape}")
    
    # Step 3: Normalize using training statistics only.
    # MinMax scaling is more stable for reconstruction-error pipelines because it
    # preserves bounded feature ranges and reduces downstream error explosion.
    scaler = MinMaxScaler(feature_range=(0.0, 1.0), clip=True)
    train_features = scaler.fit_transform(train_features)  # (T_train, N)
    val_features = scaler.transform(val_features)          # (T_val, N)
    test_features = scaler.transform(test_features)        # (T_test, N)
    
    print(f"  After normalization (MinMaxScaler fit on training data)")
    
    # Compute and store statistics for reference
    stats = {
        "train_min": scaler.data_min_,
        "train_max": scaler.data_max_,
        "feature_range": scaler.feature_range,
        "train_anomaly_ratio": np.mean(train_labels),
        "val_anomaly_ratio": np.mean(val_labels),
        "test_anomaly_ratio": np.mean(test_labels),
    }
    
    print(f"  Training anomaly ratio: {stats['train_anomaly_ratio']:.4f}")
    print(f"  Validation anomaly ratio: {stats['val_anomaly_ratio']:.4f}")
    print(f"  Test anomaly ratio: {stats['test_anomaly_ratio']:.4f}")
    
    return train_features, val_features, test_features, train_labels, val_labels, test_labels, scaler, stats


def _downsample_data(
    features: np.ndarray,
    labels: np.ndarray,
    interval: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Downsample time series by aggregating every 'interval' steps.
    
    For features: take median value in each interval
    For labels: take most common label (mode) in each interval
    
    Args:
        features: Shape (T, N) where T=time steps, N=number of sensors
        labels: Shape (T,) anomaly labels
        interval: Downsample interval (e.g., 10 seconds)
    
    Returns:
        Downsampled (features, labels)
    """
    T, N = features.shape
    
    # Calculate number of downsampled time steps
    n_downsampled = T // interval
    
    # Downsample features (median)
    features_downsampled = np.zeros((n_downsampled, N), dtype=np.float32)
    for i in range(n_downsampled):
        start_idx = i * interval
        end_idx = start_idx + interval
        features_downsampled[i] = np.median(features[start_idx:end_idx], axis=0)
    
    # Downsample labels (most common label = any 1 in the window means anomaly)
    labels_downsampled = np.zeros(n_downsampled, dtype=np.int64)
    for i in range(n_downsampled):
        start_idx = i * interval
        end_idx = start_idx + interval
        # If any sample in the interval is anomalous, mark the downsampled sample as anomalous
        labels_downsampled[i] = 1 if np.any(labels[start_idx:end_idx] == 1) else 0
    
    return features_downsampled, labels_downsampled


def create_dataloaders(
    dataset_name: str,
    data_dir: str,
    batch_size: int = 64,
    window_size: int = 5,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader, MinMaxScaler, Dict[str, np.ndarray]]:
    """
    Create PyTorch DataLoaders for train, validation, and test sets.
    
    Args:
        dataset_name: 'SWaT' or 'WADI'
        data_dir: Directory containing CSV files
        batch_size: Batch size for DataLoaders
        window_size: Sliding window size w
        num_workers: Number of worker processes for data loading
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader, scaler, stats)
    """
    
    # Load and preprocess data
    train_features, val_features, test_features, \
    train_labels, val_labels, test_labels, \
    scaler, stats = load_and_preprocess_data(
        dataset_name, data_dir, window_size=window_size
    )
    
    # Create datasets
    train_dataset = SensorDataset(train_features, train_labels, window_size)
    val_dataset = SensorDataset(val_features, val_labels, window_size)
    test_dataset = SensorDataset(test_features, test_labels, window_size)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )
    
    print(f"\n[DataLoaders] Created loaders:")
    print(f"  Train: {len(train_loader)} batches of {batch_size}")
    print(f"  Val:   {len(val_loader)} batches of {batch_size}")
    print(f"  Test:  {len(test_loader)} batches of {batch_size}")
    
    return train_loader, val_loader, test_loader, scaler, stats
