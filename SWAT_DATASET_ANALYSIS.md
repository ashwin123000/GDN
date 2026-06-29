# SWaT Dataset Analysis

This workspace contains the raw SWaT Excel exports:

- `data/SWaT_Dataset_Normal_v1_wo_header.xlsx`
- `data/SWaT_Dataset_Attack_v0_wo_header.xlsx`

## Workbook Structure

- Both files have 53 columns.
- Column 1 is `Timestamp`.
- Columns 2 through 52 are the SWaT sensor/actuator channels.
- Column 53 is `Normal/Attack`.
- The first row is a header row, even though the filenames say `wo_header`.

## File-Level Summary

### Normal file

- Sheet title: `Normal.csv`
- All data rows are labeled `Normal`.
- This file is the clean baseline and is the natural training source.

### Attack file

- Sheet title: `Combined Data`
- Labels in the data rows are binary:
  - `Normal`
  - `Attack`
- Counted labels:
  - `Normal`: 395,298 rows
  - `Attack`: 54,621 rows
- Attack ratio among data rows:
  - about `12.1%`

## What This Means For GDN

The current GDN code in this repo expects CSV files with:

- sensor columns only
- a final numeric label column
- `0` for normal and `1` for anomaly

So the uploaded SWaT Excel files are not ready for training as-is. They need conversion:

1. Drop the `Timestamp` column.
2. Keep the 51 SWaT signal columns.
3. Convert `Normal` to `0` and `Attack` to `1`.
4. Save as model-ready CSVs.

## Practical Interpretation

- The uploaded files are the full raw SWaT data, not the small smoke-test subset mentioned in the repo docs.
- The attack split is close to the dataset ratio already used in the repo config.
- Because the labels are already binary, this dataset is well suited for anomaly detection and GDN-style reconstruction-error training.

## Recommendation

If you want, the next useful step is to generate:

- a CSV conversion script for these two Excel files, or
- a full EDA script that plots sensor distributions, missingness, and attack-period drift.
