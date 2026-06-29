"""
Data Preparation Guide for GDN.
Shows how to format and prepare SWaT/WADI datasets for training.

Dataset note:
- The shipped SWaT files in this workspace are a 2,000/1,000/1,000 smoke-test subset.
- Full SWaT paper metrics require the full dataset and are not expected on the shipped subset.

Expected directory structure:
  ./data/
    SWaT_train.csv   (for training)
    SWaT_val.csv     (for validation)
    SWaT_test.csv    (for testing)
    WADI_train.csv
    WADI_val.csv
    WADI_test.csv

CSV Format:
  - Header row with column names (required)
  - Sensor columns: sensor_0, sensor_1, ..., sensor_N
  - Label column: label (last column, must be integer 0 or 1)
  - Values: floating point (or integer for labels)

Example (SWaT, 52 columns):
  sensor_0,sensor_1,...,sensor_50,label
  0.123,0.456,...,0.789,0
  1.234,2.345,...,3.456,0
  ...

Steps:
  1. Obtain raw SWaT or WADI data
  2. Split into train/val/test (see split ratios below)
  3. Convert to CSV format with sensor columns + label
  4. Save in ./data/ directory
  5. Run training: python main.py --dataset SWaT --data_dir ./data --mode train

Recommended train/val/test splits (time-series order):
  SWaT:  
    - Train: ~40% (0-40%)
    - Val:   ~20% (40-60%)
    - Test:  ~40% (60-100%)
  
  WADI:
    - Train: ~75% (0-75%)
    - Val:   ~7% (75-82%)
    - Test:  ~18% (82-100%)

Data Characteristics:
  SWaT:
    - N = 51 sensors
    - Total length: ~94,500 samples (before downsampling)
    - Anomaly ratio: ~12%
    - Anomalies: 41 deliberate attacks (labeled)
  
  WADI:
    - N = 127 sensors
    - Total length: ~150,070 samples (before downsampling)
    - Anomaly ratio: ~6%
    - Anomalies: 15 deliberate attacks (labeled)

Preprocessing applied by the codebase:
  1. Remove first 2160 samples (warmup/initialization period)
  2. Downsample: median aggregation every 10 steps
  3. Normalize: StandardScaler (zero mean, unit variance) fit on training data
  4. Windowing: Create sliding windows of size w=5

Example Python script to prepare data:

    import pandas as pd
    import numpy as np
    
    # Load raw data (assuming you have sensor columns + label column)
    raw_data = pd.read_csv('path/to/raw_data.csv')
    
    # Ensure label is last column
    if 'label' not in raw_data.columns:
        raise ValueError("Missing 'label' column")
    
    # Check sensor count
    n_sensors = len(raw_data.columns) - 1
    print(f"Detected {n_sensors} sensors")
    
    # Split into train/val/test (by time index)
    total_length = len(raw_data)
    train_idx = int(0.4 * total_length)
    val_idx = int(0.6 * total_length)
    
    train_data = raw_data.iloc[:train_idx]
    val_data = raw_data.iloc[train_idx:val_idx]
    test_data = raw_data.iloc[val_idx:]
    
    # Save
    train_data.to_csv('./data/DATASET_train.csv', index=False)
    val_data.to_csv('./data/DATASET_val.csv', index=False)
    test_data.to_csv('./data/DATASET_test.csv', index=False)
    
    print(f"Train: {len(train_data)} samples")
    print(f"Val:   {len(val_data)} samples")
    print(f"Test:  {len(test_data)} samples")

Verification checklist:
  ✓ Three CSV files exist: train, val, test
  ✓ All files have same number of columns
  ✓ Correct number of features: 51 (SWaT) or 127 (WADI)
  ✓ Label column is last column with values 0 or 1
  ✓ No missing values (or handle with interpolation)
  ✓ Features are numeric (float or int)
  ✓ At least 100 samples in each split (ideally thousands)

Common issues and solutions:

  Issue: "Column count mismatch"
  Solution: Ensure all files have same columns in same order

  Issue: "Label is not 0 or 1"
  Solution: Check label column, ensure it's binary classification (0=normal, 1=anomaly)

  Issue: "NaN or Inf values"
  Solution: Handle missing values via interpolation; remove invalid rows

  Issue: "Different feature scales"
  Solution: StandardScaler handles this automatically; ensure raw values are not huge (1e10+)

Notes:
  - Time index should be preserved (no shuffling)
  - Do not normalize before saving (GDN's preprocessing does this)
  - Keep original CSV format (no binary/compressed formats)
  - Ensure enough samples (at least 1000 per split recommended)
"""
