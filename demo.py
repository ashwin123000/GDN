"""
GDN Demo Script
Shows complete workflow: data loading → training → evaluation

Run this to see GDN in action with minimal setup.
"""

import os
import sys
import torch
import numpy as np
from pathlib import Path

# Add gdn to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'gdn'))

def print_section(title: str):
    """Print a formatted section header."""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70)


def main():
    """Run complete GDN demo."""
    
    print_section("GDN - Complete Workflow Demo")
    
    # Step 1: Check environment
    print_section("Step 1: Checking Environment")
    
    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
        print(f"  GPU Available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  GPU Device: {torch.cuda.get_device_name(0)}")
    except ImportError as e:
        print(f"✗ Error: {e}")
        sys.exit(1)
    
    try:
        import numpy
        import pandas
        import sklearn
        print(f"✓ NumPy {numpy.__version__}")
        print(f"✓ Pandas {pandas.__version__}")
        print(f"✓ scikit-learn {sklearn.__version__}")
    except ImportError as e:
        print(f"✗ Error: {e}")
        sys.exit(1)
    
    # Step 2: Import GDN modules
    print_section("Step 2: Importing GDN Modules")
    
    try:
        from config import get_dataset_config, get_global_config
        from dataset import create_dataloaders
        from model import GDN
        from train import Trainer
        from evaluate import evaluate
        print("✓ config module")
        print("✓ dataset module")
        print("✓ model module")
        print("✓ train module")
        print("✓ evaluate module")
    except ImportError as e:
        print(f"✗ Error importing GDN modules: {e}")
        sys.exit(1)
    
    # Step 3: Check data
    print_section("Step 3: Checking Data")
    
    data_dir = "./data"
    dataset_name = "SWaT"
    
    if not os.path.exists(data_dir):
        print(f"⚠ Data directory not found: {data_dir}")
        print("  Generate sample data with: python generate_sample_data.py")
        sys.exit(1)
    
    train_file = os.path.join(data_dir, f"{dataset_name}_train.csv")
    if not os.path.exists(train_file):
        print(f"⚠ Dataset not found: {train_file}")
        print("  Generate sample data with: python generate_sample_data.py")
        sys.exit(1)
    
    print(f"✓ Found {dataset_name} dataset in {data_dir}")
    
    # Step 4: Load data
    print_section("Step 4: Loading Data")
    
    try:
        config = get_dataset_config(dataset_name)
        global_config = get_global_config()
        
        train_loader, val_loader, test_loader, scaler, stats = create_dataloaders(
            dataset_name=dataset_name,
            data_dir=data_dir,
            batch_size=32,
            window_size=global_config["window_size"],
        )
        
        print(f"✓ Loaded {dataset_name} data")
        print(f"  Dataset config: {config['n_features']} sensors, embedding_dim={config['embedding_dim']}")
        print(f"  Train samples: {len(train_loader)} batches")
        print(f"  Val samples: {len(val_loader)} batches")
        print(f"  Test samples: {len(test_loader)} batches")
        
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Step 5: Initialize model
    print_section("Step 5: Initializing Model")
    
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        model = GDN(
            n_sensors=config["n_features"],
            embedding_dim=config["embedding_dim"],
            topk=config["topk"],
            hidden_dim=config["hidden_dim"],
            window_size=global_config["window_size"],
        ).to(device)
        
        n_params = sum(p.numel() for p in model.parameters())
        print(f"✓ GDN model initialized")
        print(f"  Device: {device}")
        print(f"  Total parameters: {n_params:,}")
        
    except Exception as e:
        print(f"✗ Error initializing model: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Step 6: Test forward pass
    print_section("Step 6: Testing Forward Pass")
    
    try:
        model.eval()
        with torch.no_grad():
            # Get first batch
            for x, target, label in train_loader:
                x = x.to(device)
                target = target.to(device)
                
                predictions, adjacency = model(x)
                
                print(f"✓ Forward pass successful")
                print(f"  Input shape: {x.shape}")
                print(f"  Prediction shape: {predictions.shape}")
                print(f"  Adjacency shape: {adjacency.shape}")
                print(f"  Prediction mean: {predictions.mean():.4f}, std: {predictions.std():.4f}")
                break
    
    except Exception as e:
        print(f"✗ Error in forward pass: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Step 7: Test training step
    print_section("Step 7: Testing Training Step")
    
    try:
        optimizer = torch.optim.Adam(model.parameters(), lr=global_config["lr"], betas=global_config["betas"])
        criterion = torch.nn.MSELoss()
        
        model.train()
        total_loss = 0.0
        n_batches = 0
        
        for x, target, label in train_loader:
            x = x.to(device)
            target = target.to(device)
            
            predictions, _ = model(x)
            loss = criterion(predictions, target)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            n_batches += 1
        
        avg_loss = total_loss / n_batches
        print(f"✓ Training step successful")
        print(f"  Batches processed: {n_batches}")
        print(f"  Average loss: {avg_loss:.6f}")
        
    except Exception as e:
        print(f"✗ Error in training step: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Step 8: Test evaluation
    print_section("Step 8: Testing Evaluation")
    
    try:
        metrics = evaluate(
            model=model,
            test_loader=test_loader,
            val_loader=val_loader,
            dataset_name=dataset_name,
            device=device,
            verbose=True,
        )
        
        print(f"\n✓ Evaluation successful")
        print(f"  Precision: {metrics['precision']*100:.2f}%")
        print(f"  Recall: {metrics['recall']*100:.2f}%")
        print(f"  F1-Score: {metrics['f1']:.4f}")
        
    except Exception as e:
        print(f"✗ Error in evaluation: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Final summary
    print_section("Demo Complete!")
    
    print("""
All components working correctly! 🎉

Next steps:
  1. For sample data: python generate_sample_data.py
  2. For smoke-test training: python gdn/main.py --dataset SWaT --data_dir ./data --mode train
  3. For smoke-test evaluation: python gdn/main.py --dataset SWaT --data_dir ./data --mode eval --checkpoint <path>

Documentation:
  - README.md: Overview and guide
  - API.md: Complete API reference
  - EXECUTION_GUIDE.md: Detailed workflow examples
  - ARCHITECTURE.md: Design and data flow
    """)


if __name__ == "__main__":
    main()
