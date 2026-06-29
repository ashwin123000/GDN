#!/usr/bin/env python3
"""
Quick Start Guide for GDN.
Run this script to verify installation and test basic functionality.
"""

import sys
import torch
import numpy as np

def check_environment():
    """Check if all required packages are installed."""
    print("=" * 60)
    print("GDN Environment Check")
    print("=" * 60)
    
    checks = []
    
    # Check PyTorch
    try:
        import torch
        print(f"✓ PyTorch {torch.__version__} installed")
        if torch.cuda.is_available():
            print(f"  - GPU: {torch.cuda.get_device_name(0)}")
            print(f"  - CUDA version: {torch.version.cuda}")
        else:
            print(f"  - GPU: Not available (will use CPU)")
        checks.append(True)
    except ImportError:
        print("✗ PyTorch not installed")
        checks.append(False)
    
    # Check NumPy
    try:
        import numpy as np
        print(f"✓ NumPy {np.__version__} installed")
        checks.append(True)
    except ImportError:
        print("✗ NumPy not installed")
        checks.append(False)
    
    # Check Pandas
    try:
        import pandas as pd
        print(f"✓ Pandas {pd.__version__} installed")
        checks.append(True)
    except ImportError:
        print("✗ Pandas not installed")
        checks.append(False)
    
    # Check scikit-learn
    try:
        import sklearn
        print(f"✓ scikit-learn {sklearn.__version__} installed")
        checks.append(True)
    except ImportError:
        print("✗ scikit-learn not installed")
        checks.append(False)
    
    print()
    if all(checks):
        print("✓ All dependencies satisfied!")
        return True
    else:
        print("✗ Some dependencies missing. Install with:")
        print("  pip install -r requirements.txt")
        return False


def check_gdn_imports():
    """Check if GDN modules can be imported."""
    print("=" * 60)
    print("GDN Module Check")
    print("=" * 60)
    
    try:
        from config import get_dataset_config, get_global_config
        print("✓ config module")
    except Exception as e:
        print(f"✗ config module: {e}")
        return False
    
    try:
        from dataset import create_dataloaders, SensorDataset
        print("✓ dataset module")
    except Exception as e:
        print(f"✗ dataset module: {e}")
        return False
    
    try:
        from model import GDN, SensorEmbedding, GraphStructureLearner, GraphAttentionForecaster
        print("✓ model module (all components)")
    except Exception as e:
        print(f"✗ model module: {e}")
        return False
    
    try:
        from scoring import GraphDeviationScorer
        print("✓ scoring module")
    except Exception as e:
        print(f"✗ scoring module: {e}")
        return False
    
    try:
        from train import Trainer
        print("✓ train module")
    except Exception as e:
        print(f"✗ train module: {e}")
        return False
    
    try:
        from evaluate import evaluate
        print("✓ evaluate module")
    except Exception as e:
        print(f"✗ evaluate module: {e}")
        return False
    
    print()
    return True


def test_model_instantiation():
    """Test creating a GDN model instance."""
    print("=" * 60)
    print("Model Instantiation Test")
    print("=" * 60)
    
    try:
        from model import GDN
        
        # Test with SWaT config
        model = GDN(
            n_sensors=51,
            embedding_dim=64,
            topk=15,
            hidden_dim=64,
            window_size=5,
        )
        
        # Test forward pass
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        
        x = torch.randn(32, 51, 5).to(device)  # (batch=32, sensors=51, window=5)
        pred, adj = model(x)
        
        print(f"✓ Model created successfully")
        print(f"  - Input shape: {x.shape}")
        print(f"  - Prediction shape: {pred.shape} (expected: torch.Size([32, 51]))")
        print(f"  - Adjacency shape: {adj.shape} (expected: torch.Size([51, 51]))")
        print(f"  - Device: {device}")
        print(f"  - Total parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        return True
        
    except Exception as e:
        print(f"✗ Model instantiation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def show_usage():
    """Show usage instructions."""
    print("=" * 60)
    print("Quick Start Guide")
    print("=" * 60)
    print()
    print("Note: the shipped SWaT data is a 2,000/1,000/1,000 smoke-test subset.")
    print("      Paper metrics are reference values for the full dataset only.")
    print()
    print("1. Prepare your data:")
    print("   - Place CSV files in ./data/ directory")
    print("   - Files: {DATASET}_train.csv, {DATASET}_val.csv, {DATASET}_test.csv")
    print("   - See DATA_PREPARATION.md for format details")
    print()
    print("2. Train the smoke-test model:")
    print("   python main.py --dataset SWaT --data_dir ./data --batch_size 64 --mode train")
    print()
    print("3. Evaluate the smoke-test model (if you have a checkpoint):")
    print("   python main.py --dataset SWaT --data_dir ./data --mode eval --checkpoint ./checkpoints/SWaT/best_model_epoch*.pt")
    print()
    print("For detailed information, see:")
    print("   - README.md          : Architecture and components")
    print("   - DATA_PREPARATION.md: Data format and preparation")
    print("   - config.py          : Hyperparameters")
    print()


if __name__ == "__main__":
    print()
    
    # Run checks
    env_ok = check_environment()
    print()
    
    if env_ok:
        imports_ok = check_gdn_imports()
        print()
        
        if imports_ok:
            model_ok = test_model_instantiation()
            print()
    
    show_usage()
    
    print("=" * 60)
    print("Setup verification complete!")
    print("=" * 60)
    print()
