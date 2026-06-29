"""
GDN Entry Point and CLI.
Execute: python main.py --dataset SWaT --data_dir ./data --batch_size 64 --mode train
Reference: Deng & Hooi, AAAI 2021

Dataset note: the shipped SWaT data in ./data is a 2,000/1,000/1,000 smoke-test subset.
"""

import argparse
import os
import torch
import torch.nn as nn
import numpy as np
import random

from config import get_dataset_config, get_global_config
from dataset import create_dataloaders
from model import GDN
from train import Trainer
from evaluate import evaluate


def set_seeds(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility across all sources.
    
    Args:
        seed: Random seed value (default: 42)
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    print(f"[Setup] Random seeds set to {seed}")


def parse_arguments() -> argparse.Namespace:
    """
    Parse command-line arguments.
    
    Returns:
        Parsed arguments
    """
    parser = argparse.ArgumentParser(description="Graph Deviation Network (GDN) for anomaly detection on the shipped smoke-test subset")
    
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["SWaT", "WADI"],
        default="SWaT",
        help="Dataset name (shipped SWaT data is a 2k-row smoke-test subsample)",
    )

    parser.add_argument(
        "--dataset-scale",
        type=str,
        choices=["subsample_2k", "full"],
        default="subsample_2k",
        help="Dataset scale used for honesty gating; set to full only when full SWaT/WADI data is loaded",
    )
    
    parser.add_argument(
        "--data_dir",
        type=str,
        default="./data",
        help="Directory containing dataset CSV files",
    )
    
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size for training and evaluation",
    )
    
    parser.add_argument(
        "--mode",
        type=str,
        choices=["train", "eval"],
        default="train",
        help="Mode: 'train' to train model, 'eval' to evaluate checkpoint",
    )
    
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint file for eval mode",
    )
    
    parser.add_argument(
        "--device",
        type=str,
        choices=["cpu", "cuda"],
        default=None,
        help="Device (cpu or cuda). If None, automatically selects cuda if available",
    )
    
    return parser.parse_args()


def get_device(device_arg: str = None) -> torch.device:
    """
    Get the appropriate device (CPU or CUDA).
    
    Args:
        device_arg: Device argument from CLI (None, 'cpu', or 'cuda')
    
    Returns:
        torch.device instance
    """
    if device_arg == "cpu":
        device = torch.device("cpu")
    elif device_arg == "cuda":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        # Auto-select
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if device.type == "cuda":
        print(f"[Setup] Using CUDA device: {torch.cuda.get_device_name(0)}")
    else:
        print(f"[Setup] Using CPU device")
    
    return device


def main():
    """Main entry point for GDN training and evaluation."""
    
    # Parse arguments
    args = parse_arguments()
    
    # Set reproducibility
    set_seeds(seed=42)
    
    # Get device
    device = get_device(args.device)
    
    # Load configuration
    dataset_config = get_dataset_config(args.dataset)
    global_config = get_global_config()
    
    print(f"\n[Setup] Dataset: {args.dataset}")
    print(f"        Dataset scale: {args.dataset_scale}")
    print(f"        Features: {dataset_config['n_features']}")
    print(f"        Embedding dim: {dataset_config['embedding_dim']}")
    print(f"        Top-k neighbors: {dataset_config['topk']}")
    print(f"        Hidden dim: {dataset_config['hidden_dim']}")
    print(f"        Dataset variant: {dataset_config.get('dataset_variant', 'unknown')}")
    if args.dataset_scale != "full" or dataset_config.get("dataset_variant") != "full":
        print("        NOTE: running on the shipped subsample smoke test, not the full SWaT dataset")
    
    # Create dataloaders
    train_loader, val_loader, test_loader, scaler, stats = create_dataloaders(
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        window_size=global_config["window_size"],
    )
    
    # Initialize model
    model = GDN(
        n_sensors=dataset_config["n_features"],
        embedding_dim=dataset_config["embedding_dim"],
        topk=dataset_config["topk"],
        hidden_dim=dataset_config["hidden_dim"],
        window_size=global_config["window_size"],
    ).to(device)
    
    print(f"\n[Model] GDN initialized")
    print(f"        Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    if args.mode == "train":
        # Training mode
        print(f"\n[Mode] Training")
        
        # Initialize optimizer and loss
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=global_config["lr"],
            betas=global_config["betas"],
        )
        criterion = nn.MSELoss()
        
        # Create trainer
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            max_epochs=global_config["max_epochs"],
            patience=global_config["early_stopping_patience"],
            checkpoint_dir=f"./checkpoints/{args.dataset}",
        )
        
        # Train
        best_checkpoint = trainer.train(train_loader, val_loader, verbose=True)
        
        # Evaluate on test set
        print(f"\n[Mode] Evaluation (test set)")
        evaluate(
            model=model,
            test_loader=test_loader,
            val_loader=val_loader,
            dataset_name=args.dataset,
            device=device,
            verbose=True,
            scaler=scaler,
            dataset_variant=dataset_config.get("dataset_variant", "subsample_2k"),
            dataset_scale=args.dataset_scale,
        )
        
    elif args.mode == "eval":
        # Evaluation mode
        if args.checkpoint is None:
            print("[Error] --checkpoint required for eval mode")
            return
        
        if not os.path.exists(args.checkpoint):
            print(f"[Error] Checkpoint not found: {args.checkpoint}")
            return
        
        print(f"\n[Mode] Evaluation (from checkpoint)")
        print(f"       Loading checkpoint: {args.checkpoint}")
        
        # Load checkpoint
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        
        # Evaluate
        evaluate(
            model=model,
            test_loader=test_loader,
            val_loader=val_loader,
            dataset_name=args.dataset,
            device=device,
            verbose=True,
            scaler=scaler,
            dataset_variant=dataset_config.get("dataset_variant", "subsample_2k"),
            dataset_scale=args.dataset_scale,
        )


if __name__ == "__main__":
    main()
