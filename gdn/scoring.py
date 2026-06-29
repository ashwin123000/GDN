"""
Graph Deviation Scoring Module.
Computes anomaly scores during inference based on prediction errors.
Reference: Deng & Hooi, AAAI 2021 - Section 4.3 (Graph Deviation Score)
"""

import numpy as np
import torch
from typing import Tuple, Optional


class GraphDeviationScorer:
    """
    Graph Deviation Scorer for anomaly detection during inference.
    
    Five-step algorithm:
    1. Per-sensor error: Err_i(t) = |s_i(t) - ŝ_i(t)|
    2. Robust normalization using validation statistics (median, IQR)
    3. Overall anomaly score: max over all sensors
    4. Smoothing via Simple Moving Average (SMA)
    5. Thresholding based on validation set maximum
    
    Reference: Deng & Hooi, AAAI 2021
    """
    
    def __init__(self, sma_window: int = 5, min_iqr: float = 1e-4):
        """
        Initialize the scorer.
        
        Args:
            sma_window: Window size for Simple Moving Average smoothing
            min_iqr: Minimum robust scale used to avoid exploding scores when the
                validation distribution is nearly flat.
        """
        self.sma_window = sma_window
        self.min_iqr = float(min_iqr)
        
        # Statistics computed during fit()
        self.median_errors = None  # (N,) - median error per sensor on validation
        self.iqr_errors = None     # (N,) - IQR per sensor on validation
        self.threshold = None       # scalar - max smoothed anomaly score on validation
    
    def fit(self, val_errors: np.ndarray) -> None:
        """
        Fit the scorer on validation errors.
        
        Step 2: Compute robust normalization statistics from validation set ONLY
        
        This method:
        1. Computes median and IQR for each sensor from validation errors
        2. Computes normalized anomaly scores on validation set
        3. Smooths validation scores with SMA
        4. Sets threshold = max(smoothed_validation_scores)
        
        CRITICAL: These statistics (median, IQR, threshold) are cached and reused for test data.
        The threshold is NOT recalculated on test set - it uses the validation threshold.
        
        Args:
            val_errors: Validation errors of shape (T_val, N)
                       where T_val=validation time steps, N=number of sensors
        """
        if val_errors.ndim != 2:
            raise ValueError(f"val_errors must have shape (T, N), got {val_errors.shape}")

        # val_errors: (T_val, N)
        # Compute per-sensor statistics (across validation time)
        # median: (N,)
        self.median_errors = np.median(val_errors, axis=0)

        # IQR: Q3 - Q1 for each sensor
        q1 = np.percentile(val_errors, 25, axis=0)  # (N,)
        q3 = np.percentile(val_errors, 75, axis=0)  # (N,)
        self.iqr_errors = np.maximum(q3 - q1, self.min_iqr)  # (N,)
        
        # Compute validation anomaly scores using the just-computed statistics
        # Step 1-2: Per-sensor normalized errors
        val_a = (val_errors - self.median_errors) / (self.iqr_errors + 1e-8)  # (T_val, N)
        
        # Step 3: Overall anomaly score (max over sensors)
        val_A = np.max(val_a, axis=1)  # (T_val,)
        
        # Step 4: Smoothing with SMA
        val_A_smooth = self._apply_sma(val_A)  # (T_val,)
        
        # Step 5: Threshold = max smoothed score on validation
        # This threshold is cached and reused for test set (NOT recalculated)
        self.threshold = np.max(val_A_smooth)
    
    def score(self, errors: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute anomaly scores from prediction errors (before smoothing).
        
        Steps 1-3: Compute per-sensor and overall scores using CACHED validation statistics
        
        IMPORTANT: This method uses the statistics cached during fit() on the validation set.
        It does NOT recalculate statistics on the input errors.
        
        Args:
            errors: Prediction errors of shape (T, N)
        
        Returns:
            Tuple of:
            - a: Per-sensor normalized scores of shape (T, N)
            - A: Overall anomaly scores of shape (T,)
        """
        # errors: (T, N)
        
        if self.median_errors is None or self.iqr_errors is None:
            raise RuntimeError(
                "Scorer not fitted. Call fit(val_errors) on validation set first. "
                "Must use cached validation statistics, not recalculate on test data."
            )

        # Step 1-2: Robust normalization using CACHED validation statistics
        # Do NOT recalculate median/IQR on the test errors!
        if errors.ndim != 2:
            raise ValueError(f"errors must have shape (T, N), got {errors.shape}")
        a = (errors - self.median_errors) / self.iqr_errors  # (T, N)
        
        # Step 3: Overall anomaly score (max over sensors)
        A = np.max(a, axis=1)  # (T,)
        
        return a, A
    
    def predict(self, errors: np.ndarray) -> np.ndarray:
        """
        Predict binary anomaly labels from errors.
        
        Steps 1-5: Compute scores, smooth, and threshold using CACHED validation statistics
        
        IMPORTANT: This method uses the threshold and statistics computed during fit() on the 
        validation set. It does NOT recalculate any statistics on the input errors.
        
        Args:
            errors: Prediction errors of shape (T, N)
        
        Returns:
            Binary anomaly labels of shape (T,) where 1=anomaly, 0=normal
        """
        if self.threshold is None:
            raise RuntimeError(
                "Scorer not fitted. Call fit(val_errors) on validation set first. "
                "Threshold must be computed from validation set, not test set."
            )
        
        # Compute raw anomaly scores using CACHED validation statistics
        a, A = self.score(errors)  # (T, N), (T,)
        
        # Step 4: Smoothing with SMA
        A_smooth = self._apply_sma(A)  # (T,)
        
        # Step 5: Thresholding using CACHED validation threshold
        labels = (A_smooth > self.threshold).astype(np.int64)  # (T,)
        
        return labels
    
    def _apply_sma(self, scores: np.ndarray) -> np.ndarray:
        """
        Apply Simple Moving Average smoothing.
        
        Args:
            scores: Scores of shape (T,)
        
        Returns:
            Smoothed scores of shape (T,)
        """
        if self.sma_window <= 1:
            return scores.copy()

        # Centered SMA without zero-padding artifacts at the boundaries.
        # For each time step, average only the available samples inside the window.
        window = int(self.sma_window)
        half_left = window // 2
        half_right = window - half_left
        smoothed = np.empty_like(scores, dtype=np.float64)

        for index in range(scores.shape[0]):
            start = max(0, index - half_left)
            stop = min(scores.shape[0], index + half_right)
            smoothed[index] = np.mean(scores[start:stop])

        return smoothed
    
    def get_threshold(self) -> float:
        """Get the fitted threshold."""
        if self.threshold is None:
            raise RuntimeError("Scorer not fitted. Call fit() first.")
        return self.threshold

    def set_threshold(self, threshold: float) -> None:
        """Override the fitted threshold."""
        self.threshold = float(threshold)


def compute_per_sensor_scores(
    errors: np.ndarray,
    median_errors: np.ndarray,
    iqr_errors: np.ndarray,
) -> np.ndarray:
    """
    Compute per-sensor normalized anomaly scores.
    
    Utility function for interpretability: compute a_i(t) for each sensor.
    
    Args:
        errors: Errors of shape (T, N)
        median_errors: Median errors per sensor, shape (N,)
        iqr_errors: IQR per sensor, shape (N,)
    
    Returns:
        Per-sensor normalized scores of shape (T, N)
    """
    a = (errors - median_errors) / np.maximum(iqr_errors, 1e-4)
    return a
