"""
Evaluation Module for GDN.
Computes precision, recall, F1-score and, when running on the full dataset, compares
against the paper's reference targets.
Reference: Deng & Hooi, AAAI 2021
"""

import torch
import numpy as np
from torch.utils.data import DataLoader
from typing import Dict, Tuple
from sklearn.metrics import precision_score, recall_score, f1_score

from config import TARGET_METRICS
from scoring import GraphDeviationScorer
from sklearn.metrics import precision_recall_curve


def evaluate(
    model: torch.nn.Module,
    test_loader: DataLoader,
    val_loader: DataLoader,
    dataset_name: str,
    device: torch.device,
    verbose: bool = True,
    trace_alignment: bool = False,
    trace_limit: int = 20,
    scaler=None,
    optimize_threshold: bool = True,
    dataset_variant: str = "subsample_2k",
    dataset_scale: str = "subsample_2k",
) -> Dict[str, float]:
    """
    Evaluate the trained GDN model on test set.
    
    Steps:
    1. Collect predictions and ground truth labels on full test set
    2. Fit GraphDeviationScorer on validation set
    3. Apply scorer to get binary anomaly labels on test set
    4. Compute precision, recall, F1-score
    5. Print a comparison only when running on the full dataset
    6. Output per-sensor anomaly scores at detected anomalies
    
    Args:
        model: Trained GDN model
        test_loader: Test data loader
        val_loader: Validation data loader (for scoring calibration)
        dataset_name: 'SWaT' or 'WADI'
        device: torch.device (CPU or CUDA)
        verbose: Whether to print results
        dataset_variant: Dataset variant label from config
        dataset_scale: Explicit run scale flag from the CLI
    
    Returns:
        Dictionary with metrics: {'precision', 'recall', 'f1'}
    """
    
    print(f"\n[Evaluation] Running evaluation on {dataset_name}")
    run_is_full_scale = dataset_variant == "full" and dataset_scale == "full"

    if verbose and not run_is_full_scale:
        print(f"[Reference: Paper Targets skipped - dataset_variant={dataset_variant}, not full SWaT]")
    
    # CRITICAL: Ensure model is in strict evaluation mode
    # This prevents any batch norm updates, disables dropout, and freezes statistics
    model.eval()
    
    # Step 1: Collect validation errors for scorer calibration
    # CRITICAL: These validation statistics (median, IQR) will be CACHED and reused for test set
    # Do NOT recalculate statistics on test data
    print("  Collecting validation errors (for threshold calibration)...")
    val_predictions, val_targets, val_labels, val_time_indices = _collect_predictions(model, val_loader, device)
    _print_scale_audit("validation", val_predictions, val_targets, verbose)
    val_errors = np.abs(val_predictions - val_targets)  # (T_val, N)
    
    # Step 2: Fit scorer on validation errors
    scorer = GraphDeviationScorer(sma_window=5)
    scorer.fit(val_errors)

    if optimize_threshold:
        val_labels_aligned = val_labels
        val_scores = scorer._apply_sma(scorer.score(val_errors)[1])
        best_threshold, best_f1 = _find_best_threshold(val_labels_aligned, val_scores)
        scorer.set_threshold(best_threshold)
        if verbose:
            print("\n[Threshold Calibration]")
            print(f"  Validation-best threshold: {best_threshold:.6f}")
            print(f"  Validation-best F1:        {best_f1:.4f}")
    
    # Step 3: Collect test predictions
    print("  Collecting test predictions...")
    test_predictions, test_targets, test_labels, test_time_indices = _collect_predictions(model, test_loader, device)
    test_targets = _align_target_scale(test_targets, test_predictions, scaler=scaler, verbose=verbose)
    _print_scale_audit("test", test_predictions, test_targets, verbose)
    test_errors = np.abs(test_predictions - test_targets)  # (T_test, N)

    if trace_alignment:
        _trace_window_alignment(test_loader, test_time_indices, trace_limit=trace_limit)
    
    # Step 4: Predict anomalies
    predicted_labels = scorer.predict(test_errors)  # (T_test,)
    
    # Step 5: Compute metrics
    precision = precision_score(test_labels, predicted_labels, zero_division=0)
    recall = recall_score(test_labels, predicted_labels, zero_division=0)
    f1 = f1_score(test_labels, predicted_labels, zero_division=0)
    
    metrics = {
        'precision': precision,
        'recall': recall,
        'f1': f1,
    }
    
    if verbose:
        # Print results
        print(f"\n[Metrics] {dataset_name}:")
        print(f"  Precision: {precision * 100:.2f}%")
        print(f"  Recall:    {recall * 100:.2f}%")
        print(f"  F1-Score:  {f1:.4f}")
        
        if run_is_full_scale:
            target = TARGET_METRICS[dataset_name]
            print(f"\n[Reference: Paper Targets (full dataset, comparable only to full SWaT/WADI runs)]:")
            print(f"  {'Metric':<12} {'Target':<12} {'Achieved':<12} {'Diff':<12}")
            print(f"  {'-'*48}")
            print(f"  {'Precision':<12} {target['precision']:>10.2f}% {precision*100:>10.2f}% {(precision*100-target['precision']):>10.2f}%")
            print(f"  {'Recall':<12} {target['recall']:>10.2f}% {recall*100:>10.2f}% {(recall*100-target['recall']):>10.2f}%")
            print(f"  {'F1-Score':<12} {target['f1']:>10.4f} {f1:>10.4f} {(f1-target['f1']):>10.4f}")
        else:
            print("\n[Comparison skipped: running on subsample smoke test]")
            print("  The paper targets are full-dataset reference values and are not directly comparable here.")
        
        # Print top anomalous sensors at detected anomalies
        print(f"\n[Interpretability] Top-3 Anomalous Sensors at Detected Anomalies:")
        a, A = scorer.score(test_errors)  # (T, N) per-sensor scores
        
        # Find detected anomalies
        anomaly_indices = np.where(predicted_labels == 1)[0]
        
        if len(anomaly_indices) > 0:
            # Show first 5 detected anomalies
            for i, idx in enumerate(anomaly_indices[:min(5, len(anomaly_indices))]):
                sensor_scores = a[idx]  # (N,)
                top3_sensors = np.argsort(sensor_scores)[-3:][::-1]
                top3_scores = sensor_scores[top3_sensors]
                absolute_t = int(test_time_indices[idx])
                print(f"  Anomaly @t={absolute_t:5d}: sensors {top3_sensors[0]}, {top3_sensors[1]}, {top3_sensors[2]} " + 
                      f"(scores: {top3_scores[0]:.3f}, {top3_scores[1]:.3f}, {top3_scores[2]:.3f})")
        else:
            print("  No anomalies detected.")
    
    return metrics


def _collect_predictions(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Run model on entire dataset and collect predictions.
    
    Args:
        model: GDN model
        data_loader: Data loader
        device: torch.device
    
    Returns:
        Tuple of (predictions, targets, labels, time_indices)
        - predictions: (T, N) model predictions
        - targets: (T, N) ground truth sensor values
        - labels: (T,) anomaly labels
        - time_indices: (T,) absolute target timestamps in the unshifted series
    """
    # Ensure model is in evaluation mode and gradients are disabled
    model.eval()
    all_predictions = []
    all_targets = []
    all_labels = []
    all_time_indices = []

    dataset = data_loader.dataset
    if not hasattr(dataset, "valid_indices"):
        raise AttributeError("Expected dataset to expose valid_indices for timestamp alignment.")
    valid_indices = np.asarray(dataset.valid_indices)
    
    with torch.no_grad():
        for batch_idx, (x, target, label) in enumerate(data_loader):
            # Move to device
            x = x.to(device)
            target = target.to(device)
            
            # Forward pass (no gradients)
            predictions, _ = model(x)
            
            all_predictions.append(predictions.cpu().numpy())
            all_targets.append(target.cpu().numpy())
            all_labels.append(label.cpu().numpy())

    batch_size = data_loader.batch_size or 1
    aligned_time_indices = valid_indices[: len(np.concatenate(all_labels))]

    predictions = np.vstack(all_predictions)  # (T, N)
    targets = np.vstack(all_targets)          # (T, N)
    labels = np.concatenate(all_labels)       # (T,)
    time_indices = np.asarray(aligned_time_indices, dtype=np.int64)

    if predictions.shape[0] != targets.shape[0] or predictions.shape[0] != labels.shape[0]:
        raise RuntimeError("Prediction, target, and label lengths are misaligned.")

    return predictions, targets, labels, time_indices


def _trace_window_alignment(
    data_loader: DataLoader,
    time_indices: np.ndarray,
    trace_limit: int = 20,
) -> None:
    """
    Print a compact mapping from prediction row index to absolute timestamp and
    the input window indices used for that prediction.
    """
    dataset = data_loader.dataset
    window_size = int(dataset.window_size)
    max_items = min(int(trace_limit), len(time_indices))

    print("\n[Alignment Trace]")
    for predicted_index in range(max_items):
        absolute_timestamp = int(time_indices[predicted_index])
        input_start = absolute_timestamp - window_size
        input_stop = absolute_timestamp - 1
        target_index = absolute_timestamp
        print(
            f"  predicted index {predicted_index:2d} -> absolute timestamp {absolute_timestamp:4d} "
            f"-> target index {target_index:4d} | input window [{input_start}, {input_stop}]"
        )


def _print_scale_audit(split_name: str, predictions: np.ndarray, targets: np.ndarray, verbose: bool) -> None:
    """Print the value ranges of predictions and targets before error subtraction."""
    if not verbose:
        return

    print(f"\n[Scale Audit - {split_name}]")
    print(
        f"  targets:     min={targets.min():.6f}, max={targets.max():.6f}, "
        f"mean={targets.mean():.6f}, std={targets.std():.6f}"
    )
    print(
        f"  predictions: min={predictions.min():.6f}, max={predictions.max():.6f}, "
        f"mean={predictions.mean():.6f}, std={predictions.std():.6f}"
    )


def _find_best_threshold(labels: np.ndarray, scores: np.ndarray) -> Tuple[float, float]:
    """Find the threshold that maximizes F1 on validation scores."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    if thresholds.size == 0:
        return float(np.max(scores)), 0.0

    f1_values = (2 * precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-12)
    best_index = int(np.argmax(f1_values))
    return float(thresholds[best_index]), float(f1_values[best_index])


def _align_target_scale(
    targets: np.ndarray,
    predictions: np.ndarray,
    scaler=None,
    verbose: bool = True,
) -> np.ndarray:
    """
    Ensure targets and predictions are in the same domain before computing errors.

    If predictions are in [0, 1] but targets are clearly raw-scale, transform targets
    with the provided scaler when available.
    """
    if targets.size == 0:
        return targets

    target_max = float(np.max(targets))
    prediction_max = float(np.max(predictions))

    raw_like_targets = target_max > 1.5
    scaled_like_predictions = prediction_max <= 1.5

    if raw_like_targets and scaled_like_predictions:
        if scaler is None:
            raise RuntimeError(
                "Detected a raw/scaled domain mismatch: targets look raw but predictions look scaled. "
                "Pass the fitted scaler into evaluate(..., scaler=...) so targets can be aligned."
            )

        if verbose:
            print("\n[Scale Audit] Raw/scaled mismatch detected.")
            print("  Transforming targets with the fitted scaler before error computation.")

        # In the normal GDN pipeline targets should already be scaled. This path is a
        # defensive fallback for evaluation setups that accidentally feed raw targets.
        return scaler.transform(targets)

    return targets
