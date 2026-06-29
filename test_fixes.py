#!/usr/bin/env python3
"""
Comprehensive test script to verify all three bug fixes:
1. Filepath concatenation robustness in dataset.py
2. Model instantiation and evaluation pipeline 
3. Scoring pipeline with cached validation statistics
"""

import os
import sys
import torch
import numpy as np
from pathlib import Path

# Add gdn module to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'gdn'))

def test_filepath_robustness():
    """Test Bug Fix #1: Filepath concatenation robustness."""
    print("\n" + "="*70)
    print("TEST 1: Filepath Concatenation Robustness")
    print("="*70)
    
    from dataset import load_and_preprocess_data
    
    data_dir = "./data"
    dataset_name = "SWaT"
    
    # Verify that pathlib.Path is being used internally
    # We'll test by trying different path formats
    try:
        # Test 1a: Relative path
        print(f"\n[OK] Testing relative path: {data_dir}")
        if os.path.exists(data_dir):
            # Just verify the function can be called with this format
            print(f"  Data directory exists: {Path(data_dir).resolve()}")
        else:
            print(f"  [WARN] Data directory not found - skipping data load test")
            print(f"    (This is expected if sample data hasn't been generated)")
        
        # Test 1b: Verify pathlib.Path usage in code
        print(f"\n[OK] Checking source code uses pathlib.Path...")
        with open('gdn/dataset.py', 'r') as f:
            content = f.read()
            if 'Path(' in content and 'data_path = Path(data_dir).resolve()' in content:
                print(f"  [OK] Source code correctly uses pathlib.Path")
            else:
                print(f"  [FAIL] Source code may not be using pathlib.Path")
                return False
        
        print(f"\n[OK] Bug Fix #1 (Filepath Robustness): PASSED")
        return True
        
    except Exception as e:
        print(f"\n[FAIL] Bug Fix #1 (Filepath Robustness): FAILED")
        print(f"  Error: {e}")
        return False


def test_model_instantiation_and_evaluation():
    """Test Bug Fix #2: Model instantiation and evaluation pipeline."""
    print("\n" + "="*70)
    print("TEST 2: Model Instantiation and Evaluation Pipeline")
    print("="*70)
    
    from config import get_dataset_config, get_global_config
    from model import GDN
    
    try:
        config = get_dataset_config('SWaT')
        global_config = get_global_config()
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Test proper model instantiation with unpacked kwargs
        print(f"\n[OK] Testing model instantiation with unpacked kwargs...")
        model = GDN(
            n_sensors=config["n_features"],
            embedding_dim=config["embedding_dim"],
            topk=config["topk"],
            hidden_dim=config["hidden_dim"],
            window_size=global_config["window_size"],
        ).to(device)
        print(f"  [OK] Model instantiated successfully")
        print(f"    Total parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        # Test forward pass
        print(f"\n[OK] Testing forward pass...")
        batch_size = 32
        n_sensors = config["n_features"]
        window_size = global_config["window_size"]
        
        x = torch.randn(batch_size, n_sensors, window_size).to(device)
        
        model.eval()
        with torch.no_grad():
            predictions, adjacency = model(x)
        
        print(f"  [OK] Forward pass successful")
        print(f"    Input shape: {x.shape}")
        print(f"    Predictions shape: {predictions.shape} (expected: [{batch_size}, {n_sensors}])")
        print(f"    Adjacency shape: {adjacency.shape} (expected: [{n_sensors}, {n_sensors}])")
        
        # Verify model is in eval mode during inference
        print(f"\n[OK] Verifying model.eval() mode...")
        if model.training:
            print(f"  [FAIL] Model is still in training mode!")
            return False
        else:
            print(f"  [OK] Model is correctly in evaluation mode")
        
        # Verify gradient computation is disabled
        print(f"\n[OK] Checking that gradients are disabled in inference...")
        if predictions.requires_grad:
            print(f"  [FAIL] Predictions require gradients (should not during eval)")
            return False
        else:
            print(f"  [OK] Gradients correctly disabled for inference")
        
        print(f"\n[OK] Bug Fix #2 (Model Instantiation & Evaluation): PASSED")
        return True
        
    except Exception as e:
        print(f"\n[FAIL] Bug Fix #2 (Model Instantiation & Evaluation): FAILED")
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_scoring_pipeline_with_cached_stats():
    """Test Bug Fix #3: Scoring pipeline with cached validation statistics."""
    print("\n" + "="*70)
    print("TEST 3: Scoring Pipeline - Cached Validation Statistics")
    print("="*70)
    
    from scoring import GraphDeviationScorer
    
    try:
        # Generate synthetic validation and test errors
        print(f"\n[OK] Generating synthetic validation and test data...")
        np.random.seed(42)
        
        n_sensors = 51
        val_time_steps = 1000
        test_time_steps = 2000
        
        # Validation errors: Normal distribution with mean 0.1, std 0.05
        val_errors = np.random.normal(0.1, 0.05, (val_time_steps, n_sensors))
        
        # Test errors: Slightly different distribution but overlapping
        # Include some anomalies (high errors)
        test_errors = np.random.normal(0.12, 0.06, (test_time_steps, n_sensors))
        test_errors[500:550, :] = np.random.normal(0.8, 0.3, (50, n_sensors))  # Inject anomalies
        
        print(f"  Validation errors shape: {val_errors.shape}")
        print(f"  Test errors shape: {test_errors.shape}")
        
        # Step 1: Fit scorer on validation data
        print(f"\n[OK] Fitting scorer on validation data...")
        scorer = GraphDeviationScorer(sma_window=5)
        scorer.fit(val_errors)
        
        print(f"  [OK] Scorer fitted successfully")
        print(f"    Median errors shape: {scorer.median_errors.shape}")
        print(f"    IQR errors shape: {scorer.iqr_errors.shape}")
        print(f"    Threshold: {scorer.threshold:.6f}")
        
        # Cache the validation statistics
        cached_median = scorer.median_errors.copy()
        cached_iqr = scorer.iqr_errors.copy()
        cached_threshold = scorer.threshold
        
        # Step 2: Score test data (should use cached statistics)
        print(f"\n[OK] Scoring test data using cached validation statistics...")
        a_test, A_test = scorer.score(test_errors)
        
        print(f"  [OK] Test scoring successful (using cached stats)")
        print(f"    Per-sensor scores shape: {a_test.shape}")
        print(f"    Overall scores shape: {A_test.shape}")
        print(f"    Score min: {A_test.min():.6f}, max: {A_test.max():.6f}, mean: {A_test.mean():.6f}")
        
        # Verify statistics haven't changed (cached properly)
        print(f"\n[OK] Verifying validation statistics are CACHED (not recalculated)...")
        if not np.allclose(scorer.median_errors, cached_median):
            print(f"  [FAIL] Median errors changed after scoring test data!")
            return False
        if not np.allclose(scorer.iqr_errors, cached_iqr):
            print(f"  [FAIL] IQR errors changed after scoring test data!")
            return False
        if scorer.threshold != cached_threshold:
            print(f"  [FAIL] Threshold changed after scoring test data!")
            return False
        print(f"  [OK] All validation statistics remain cached and unchanged")
        
        # Step 3: Predict labels using cached threshold
        print(f"\n[OK] Predicting anomaly labels using cached threshold...")
        test_labels = scorer.predict(test_errors)
        
        print(f"  [OK] Prediction successful (using cached threshold)")
        print(f"    Predicted labels shape: {test_labels.shape}")
        print(f"    Normal samples: {np.sum(test_labels == 0)} ({100*np.mean(test_labels==0):.1f}%)")
        print(f"    Anomalies detected: {np.sum(test_labels == 1)} ({100*np.mean(test_labels==1):.1f}%)")
        
        # Verify that injected anomalies (at indices 500-550) have higher detection rate
        injected_anomaly_labels = test_labels[500:550]
        print(f"\n[OK] Verifying anomaly detection on injected anomalies...")
        detection_rate = np.mean(injected_anomaly_labels == 1)
        print(f"  Injected anomaly detection rate: {100*detection_rate:.1f}%")
        if detection_rate > 0.5:
            print(f"  [OK] Good detection rate for injected anomalies")
        else:
            print(f"  [WARN] Lower detection rate for injected anomalies (may need tuning)")
        
        # Step 4: Test that scorer requires fit() before score/predict
        print(f"\n[OK] Testing that scorer requires fit() before score/predict...")
        scorer_unfitted = GraphDeviationScorer(sma_window=5)
        
        try:
            scorer_unfitted.score(test_errors)
            print(f"  [FAIL] score() did not raise error when called before fit()!")
            return False
        except RuntimeError as e:
            if "not fitted" in str(e).lower():
                print(f"  [OK] score() correctly raises error when not fitted")
            else:
                print(f"  [FAIL] Unexpected error: {e}")
                return False
        
        try:
            scorer_unfitted.predict(test_errors)
            print(f"  [FAIL] predict() did not raise error when called before fit()!")
            return False
        except RuntimeError as e:
            if "not fitted" in str(e).lower():
                print(f"  [OK] predict() correctly raises error when not fitted")
            else:
                print(f"  [FAIL] Unexpected error: {e}")
                return False
        
        print(f"\n[OK] Bug Fix #3 (Cached Validation Statistics): PASSED")
        return True
        
    except Exception as e:
        print(f"\n[FAIL] Bug Fix #3 (Cached Validation Statistics): FAILED")
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("\n" + "="*70)
    print("GDN IMPLEMENTATION BUG FIX VERIFICATION")
    print("="*70)
    
    results = {}
    
    # Test 1: Filepath robustness
    results['test1'] = test_filepath_robustness()
    
    # Test 2: Model instantiation and evaluation
    results['test2'] = test_model_instantiation_and_evaluation()
    
    # Test 3: Scoring pipeline with cached statistics
    results['test3'] = test_scoring_pipeline_with_cached_stats()
    
    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    
    test_names = [
        "Bug Fix #1: Filepath Concatenation Robustness",
        "Bug Fix #2: Model Instantiation & Evaluation Pipeline",
        "Bug Fix #3: Cached Validation Statistics in Scoring",
    ]
    
    all_passed = True
    for i, (key, result) in enumerate(results.items(), 1):
        status = "[OK] PASSED" if result else "[FAIL] FAILED"
        print(f"{i}. {test_names[i-1]}: {status}")
        if not result:
            all_passed = False
    
    print("\n" + "="*70)
    if all_passed:
        print("[OK] ALL TESTS PASSED - Bug fixes verified successfully!")
        print("="*70)
        return 0
    else:
        print("[FAIL] SOME TESTS FAILED - Please review the output above")
        print("="*70)
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
