"""
Configuration module for Graph Deviation Network (GDN).
Defines global hyperparameters and dataset-specific configurations.
Reference: Deng & Hooi, AAAI 2021 - "Graph Neural Network-Based Anomaly Detection in Multivariate Time Series"
"""

from dataclasses import dataclass
from typing import Dict, Any

# Global training configuration - applies to all datasets
GLOBAL_CONFIG: Dict[str, Any] = {
    "optimizer": "adam",
    "lr": 1e-3,
    "betas": (0.9, 0.99),
    "max_epochs": 50,
    "early_stopping_patience": 10,
    "window_size": 5,          # sliding window w = 5 for ALL datasets
    "loss": "MSE",
}

# Dataset-specific configurations
DATASET_CONFIG: Dict[str, Dict[str, Any]] = {
    "SWaT": {
        "n_features": 51,
        "embedding_dim": 64,    # d = 64
        "topk": 15,             # k = 15
        "hidden_dim": 64,       # hidden layer neurons = 64
        "dataset_variant": "subsample_2k",
        "train_samples": 2000,
        "val_samples": 1000,
        "test_samples": 1000,
        "anomaly_ratio": 0.1197,
        "downsample_interval": 10,   # seconds
        "warmup_samples": 2160,      # remove first 2160 samples
    },
    "WADI": {
        "n_features": 127,
        "embedding_dim": 128,   # d = 128
        "topk": 30,             # k = 30
        "hidden_dim": 128,      # hidden layer neurons = 128
        "dataset_variant": "full",
        "train_samples": 118795,
        "val_samples": None,
        "test_samples": 17275,
        "anomaly_ratio": 0.0599,
        "downsample_interval": 10,
        "warmup_samples": 2160,
    },
}

# Paper reference metrics for the full dataset only; not directly comparable to the shipped subsample.
TARGET_METRICS: Dict[str, Dict[str, float]] = {
    "SWaT":  {"precision": 99.35, "recall": 68.12, "f1": 0.81},
    "WADI":  {"precision": 97.50, "recall": 40.19, "f1": 0.57},
}


def get_dataset_config(dataset_name: str) -> Dict[str, Any]:
    """
    Retrieve the configuration for a specific dataset.
    
    Args:
        dataset_name: Name of the dataset ('SWaT' or 'WADI')
        
    Returns:
        Dictionary containing dataset-specific hyperparameters
        
    Raises:
        ValueError: If dataset_name is not supported
    """
    if dataset_name not in DATASET_CONFIG:
        raise ValueError(f"Unknown dataset: {dataset_name}. Supported: {list(DATASET_CONFIG.keys())}")
    return DATASET_CONFIG[dataset_name]


def get_global_config() -> Dict[str, Any]:
    """
    Retrieve the global training configuration.
    
    Returns:
        Dictionary containing global hyperparameters
    """
    return GLOBAL_CONFIG.copy()
