"""
Sample Data Generator for GDN Testing
Creates synthetic SWaT and WADI-like datasets for quick testing and development.

Usage:
    python generate_sample_data.py

This will create:
    ./data/SWaT_train.csv
    ./data/SWaT_val.csv
    ./data/SWaT_test.csv
    ./data/WADI_train.csv
    ./data/WADI_val.csv
    ./data/WADI_test.csv

Each dataset includes normal and anomalous samples.
"""

import numpy as np
import pandas as pd
import os
from datetime import datetime


def generate_dataset(
    dataset_name: str,
    n_sensors: int,
    n_train: int = 1000,
    n_val: int = 500,
    n_test: int = 500,
    anomaly_ratio: float = 0.1,
    seed: int = 42,
) -> None:
    """
    Generate synthetic sensor dataset with normal and anomalous samples.
    
    Args:
        dataset_name: Name of dataset (SWaT or WADI)
        n_sensors: Number of sensors
        n_train: Number of training samples
        n_val: Number of validation samples
        n_test: Number of test samples
        anomaly_ratio: Ratio of anomalies in test set
        seed: Random seed for reproducibility
    """
    np.random.seed(seed)
    
    print(f"\n[Generator] Creating {dataset_name} dataset")
    print(f"  Sensors: {n_sensors}")
    print(f"  Train: {n_train}, Val: {n_val}, Test: {n_test}")
    
    os.makedirs('data', exist_ok=True)
    
    # Generate train split (mostly normal)
    X_train = np.random.randn(n_train, n_sensors) * 0.5 + np.random.randn(n_sensors) * 2
    y_train = np.zeros(n_train, dtype=int)
    y_train[np.random.choice(n_train, int(n_train * 0.02), replace=False)] = 1  # 2% anomalies
    
    # Generate validation split (for scorer calibration)
    X_val = np.random.randn(n_val, n_sensors) * 0.5 + np.random.randn(n_sensors) * 2
    y_val = np.zeros(n_val, dtype=int)
    y_val[np.random.choice(n_val, int(n_val * 0.05), replace=False)] = 1  # 5% anomalies
    
    # Generate test split (with configurable anomalies)
    X_test = np.random.randn(n_test, n_sensors) * 0.5 + np.random.randn(n_sensors) * 2
    y_test = np.zeros(n_test, dtype=int)
    n_anomalies = max(1, int(n_test * anomaly_ratio))
    anomaly_indices = np.random.choice(n_test, n_anomalies, replace=False)
    y_test[anomaly_indices] = 1  # Add anomalies with larger magnitude
    X_test[anomaly_indices] += np.random.randn(n_anomalies, n_sensors) * 3
    
    # Add some temporal structure (AR-like)
    for t in range(1, n_train):
        X_train[t] += 0.7 * X_train[t-1]
    for t in range(1, n_val):
        X_val[t] += 0.7 * X_val[t-1]
    for t in range(1, n_test):
        X_test[t] += 0.7 * X_test[t-1]
    
    # Create DataFrames
    columns = [f'sensor_{i}' for i in range(n_sensors)] + ['label']
    
    df_train = pd.DataFrame(np.hstack([X_train, y_train.reshape(-1, 1)]), columns=columns)
    df_val = pd.DataFrame(np.hstack([X_val, y_val.reshape(-1, 1)]), columns=columns)
    df_test = pd.DataFrame(np.hstack([X_test, y_test.reshape(-1, 1)]), columns=columns)
    
    # Save
    train_file = f'data/{dataset_name}_train.csv'
    val_file = f'data/{dataset_name}_val.csv'
    test_file = f'data/{dataset_name}_test.csv'
    
    df_train.to_csv(train_file, index=False)
    df_val.to_csv(val_file, index=False)
    df_test.to_csv(test_file, index=False)
    
    print(f"  ✓ Saved {train_file}: {df_train.shape}")
    print(f"  ✓ Saved {val_file}: {df_val.shape}")
    print(f"  ✓ Saved {test_file}: {df_test.shape}")
    print(f"    - Train anomalies: {y_train.sum()} ({100*y_train.mean():.1f}%)")
    print(f"    - Val anomalies: {y_val.sum()} ({100*y_val.mean():.1f}%)")
    print(f"    - Test anomalies: {y_test.sum()} ({100*y_test.mean():.1f}%)")


def main():
    """Generate sample datasets."""
    print("="*70)
    print("GDN Sample Data Generator")
    print("="*70)
    
    # Generate SWaT-like dataset
    generate_dataset(
        dataset_name='SWaT',
        n_sensors=51,
        n_train=2000,
        n_val=1000,
        n_test=1000,
        anomaly_ratio=0.12,
    )
    
    # Generate WADI-like dataset
    generate_dataset(
        dataset_name='WADI',
        n_sensors=127,
        n_train=5000,
        n_val=2000,
        n_test=2000,
        anomaly_ratio=0.06,
    )
    
    print("\n" + "="*70)
    print("✅ Sample datasets created successfully!")
    print("="*70)
    print("\nYou can now train the GDN model:")
    print("  python gdn/main.py --dataset SWaT --data_dir ./data --batch_size 32 --mode train")
    print("  python gdn/main.py --dataset WADI --data_dir ./data --batch_size 32 --mode train")
    print()


if __name__ == "__main__":
    main()
