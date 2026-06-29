"""
GDN Configuration Viewer
Displays all hyperparameters and configurations for both datasets.

Usage:
    python view_config.py
"""

import sys
import os

# Add gdn to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'gdn'))

from config import GLOBAL_CONFIG, DATASET_CONFIG, TARGET_METRICS


def format_value(value):
    """Format configuration value for display."""
    if isinstance(value, float):
        return f"{value:.6f}".rstrip('0').rstrip('.')
    elif isinstance(value, tuple):
        return f"({', '.join(format_value(v) for v in value)})"
    return str(value)


def print_section(title: str):
    """Print a formatted section header."""
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80)


def main():
    """Display all GDN configurations."""
    
    print("\n" + "="*80)
    print("GDN - CONFIGURATION VIEWER")
    print("Graph Deviation Network - AAAI 2021")
    print("="*80)
    print("\n[Dataset Note] SWaT in this workspace is a 2,000/1,000/1,000 smoke-test subset.")
    print("               Paper metrics below are full-dataset reference values only.\n")
    
    # Global configuration
    print_section("GLOBAL CONFIGURATION (All Datasets)")
    print("\nTraining & Optimization:")
    for key, value in sorted(GLOBAL_CONFIG.items()):
        print(f"  {key:.<30} {format_value(value)}")
    
    # Dataset configurations
    for dataset_name in ["SWaT", "WADI"]:
        print_section(f"{dataset_name} - DATASET CONFIGURATION")
        
        config = DATASET_CONFIG[dataset_name]
        
        print("\nArchitecture:")
        arch_keys = ["n_features", "embedding_dim", "topk", "hidden_dim", "window_size"]
        for key in arch_keys:
            if key in config or key == "window_size":
                value = config.get(key, GLOBAL_CONFIG.get(key))
                print(f"  {key:.<30} {value}")
        
        print("\nPreprocessing:")
        prep_keys = ["warmup_samples", "downsample_interval"]
        for key in prep_keys:
            if key in config:
                print(f"  {key:.<30} {config[key]}")
        
        print("\nDataset Statistics:")
        stat_keys = ["train_samples", "test_samples", "anomaly_ratio"]
        for key in stat_keys:
            if key in config:
                value = config[key]
                if isinstance(value, float):
                    print(f"  {key:.<30} {value:.4f}")
                else:
                    print(f"  {key:.<30} {value:,}")
    
    # Target metrics
    print_section("TARGET METRICS (PAPER REFERENCE ONLY)")
    print("\nReference Results:")
    
    for dataset_name in ["SWaT", "WADI"]:
        metrics = TARGET_METRICS[dataset_name]
        print(f"\n  {dataset_name}:")
        print(f"    Precision:  {metrics['precision']:>6.2f}%")
        print(f"    Recall:     {metrics['recall']:>6.2f}%")
        print(f"    F1-Score:   {metrics['f1']:>6.4f}")
    
    # Summary table
    print_section("SUMMARY TABLE")
    
    print(f"\n{'Dataset':<12} {'Sensors':<12} {'Embedding':<12} {'Top-K':<12} {'Hidden':<12}")
    print("-" * 60)
    
    for dataset_name in ["SWaT", "WADI"]:
        config = DATASET_CONFIG[dataset_name]
        print(f"{dataset_name:<12} {config['n_features']:<12} {config['embedding_dim']:<12} "
              f"{config['topk']:<12} {config['hidden_dim']:<12}")
    
    # Model sizes (approximate)
    print_section("APPROXIMATE MODEL SIZE")
    
    for dataset_name in ["SWaT", "WADI"]:
        config = DATASET_CONFIG[dataset_name]
        N = config['n_features']
        d = config['embedding_dim']
        h = config['hidden_dim']
        w = GLOBAL_CONFIG['window_size']
        
        # Approximate parameter count
        embedding_params = N * d  # Sensor embeddings
        W_params = d * w  # Feature extraction weight
        attention_params = 4 * d  # Attention parameter vector
        fc_params = (N * d) * h + h + h * N + N  # Output FC layers
        total_params = embedding_params + W_params + attention_params + fc_params
        
        memory_bytes = total_params * 4  # float32
        memory_mb = memory_bytes / (1024 * 1024)
        
        print(f"\n  {dataset_name}:")
        print(f"    Embedding:       {embedding_params:>10,} params")
        print(f"    Weight matrix:   {W_params:>10,} params")
        print(f"    Attention:       {attention_params:>10,} params")
        print(f"    FC layers:       {fc_params:>10,} params")
        print(f"    ────────────────────────────")
        print(f"    Total:           {total_params:>10,} params (~{memory_mb:.1f} MB)")
    
    # Tips
    print_section("CONFIGURATION NOTES")
    
    print("""
1. HYPERPARAMETERS
   - All values are fixed per paper (Deng & Hooi, AAAI 2021)
   - Can be modified in gdn/config.py for experimentation
   - Window size = 5 used for ALL datasets

2. PREPROCESSING
   - Warmup samples (2160) removed to skip initialization phase
   - Downsampling to 10-second intervals (median aggregation)
   - StandardScaler normalization fitted on training data ONLY
   - SWaT shipped data is a 2k/1k/1k smoke-test subset, not the full dataset

3. MODEL ARCHITECTURE
   - Embedding dimension: 64 (SWaT), 128 (WADI)
   - Top-k neighbors: 15 (SWaT), 30 (WADI)
   - Hidden layer: 64 (SWaT), 128 (WADI)

4. TRAINING
   - Optimizer: Adam (lr=1e-3, betas=(0.9, 0.99))
   - Loss: Mean Squared Error (MSE)
   - Max epochs: 50
   - Early stopping: patience=10
   - Device: Auto-detected (GPU preferred, CPU fallback)

5. EVALUATION
   - Metrics: Precision, Recall, F1-Score
   - Anomaly threshold: Max score on validation set
   - Paper reference metrics are not directly comparable to the shipped subset
   - Smoothing: Simple Moving Average (window=5)
   - Robust normalization: Median/IQR (not mean/std)

6. REPRODUCIBILITY
   - Random seed: 42 (torch, numpy, random)
   - CUDA deterministic: True
   - Results should be reproducible across runs
    """)
    
    print("\n" + "="*80)
    print("For more information, see:")
    print("  - README.md: Complete overview")
    print("  - API.md: API reference")
    print("  - ARCHITECTURE.md: Design details")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
