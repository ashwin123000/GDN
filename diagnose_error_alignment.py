#!/usr/bin/env python3
"""
Diagnostics for GDN preprocessing and reconstruction-error alignment.

Usage:
    python diagnose_error_alignment.py --dataset SWaT --data_dir ./data --checkpoint ./checkpoints/SWaT/best_model.pt
"""

import argparse
import os
import sys
from typing import Dict, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "gdn"))

from config import get_dataset_config, get_global_config
from dataset import create_dataloaders
from model import GDN


def _collect_errors(model: torch.nn.Module, loader, device: torch.device) -> np.ndarray:
    model.eval()
    all_errors = []

    with torch.no_grad():
        for x, target, _ in loader:
            x = x.to(device)
            target = target.to(device)
            predictions, _ = model(x)
            errors = torch.abs(target - predictions).cpu().numpy()
            all_errors.append(errors)

    return np.vstack(all_errors) if all_errors else np.empty((0, 0), dtype=np.float32)


def _summarize(name: str, array: np.ndarray) -> None:
    flat = np.asarray(array).reshape(-1)
    if flat.size == 0:
        print(f"{name}: empty")
        return

    print(
        f"{name}: "
        f"mean={flat.mean():.6f}, "
        f"std={flat.std():.6f}, "
        f"p50={np.percentile(flat, 50):.6f}, "
        f"p90={np.percentile(flat, 90):.6f}, "
        f"p99={np.percentile(flat, 99):.6f}, "
        f"max={flat.max():.6f}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect GDN error alignment")
    parser.add_argument("--dataset", choices=["SWaT", "WADI"], default="SWaT")
    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    args = parser.parse_args()

    device = torch.device(
        "cuda" if args.device == "cuda" and torch.cuda.is_available()
        else "cpu" if args.device == "cpu"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    dataset_config = get_dataset_config(args.dataset)
    global_config = get_global_config()

    train_loader, val_loader, test_loader, scaler, stats = create_dataloaders(
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        window_size=global_config["window_size"],
    )

    model = GDN(
        n_sensors=dataset_config["n_features"],
        embedding_dim=dataset_config["embedding_dim"],
        topk=dataset_config["topk"],
        hidden_dim=dataset_config["hidden_dim"],
        window_size=global_config["window_size"],
    ).to(device)

    if args.checkpoint is not None:
        state_dict = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(state_dict)

    print("\n[Dataset Stats]")
    print(f"train anomaly ratio: {stats['train_anomaly_ratio']:.6f}")
    print(f"val anomaly ratio:   {stats['val_anomaly_ratio']:.6f}")
    print(f"test anomaly ratio:  {stats['test_anomaly_ratio']:.6f}")
    print(f"feature range:       {scaler.feature_range}")

    print("\n[Raw Reconstruction Errors]")
    train_errors = _collect_errors(model, train_loader, device)
    val_errors = _collect_errors(model, val_loader, device)
    test_errors = _collect_errors(model, test_loader, device)

    _summarize("train abs error", train_errors)
    _summarize("val abs error", val_errors)
    _summarize("test abs error", test_errors)

    if train_errors.size and val_errors.size:
        train_flat = train_errors.reshape(-1)
        val_flat = val_errors.reshape(-1)
        print("\n[Alignment Checks]")
        print(f"train/val median ratio: {np.median(val_flat) / (np.median(train_flat) + 1e-8):.6f}")
        print(f"train/val p99 ratio:    {np.percentile(val_flat, 99) / (np.percentile(train_flat, 99) + 1e-8):.6f}")
        print(f"train/val max ratio:    {np.max(val_flat) / (np.max(train_flat) + 1e-8):.6f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
