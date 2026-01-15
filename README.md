# C-MAPSS FD001 — RUL Prediction (1D CNN)

This repository contains a solution for predicting **Remaining Useful Life (RUL)** using NASA’s **C-MAPSS FD001** engine dataset.  
The implementation is provided as a single end-to-end notebook.

## Repository Structure

- `Submission.ipynb`  
  Main notebook: data loading, preprocessing, EDA, windowing, model training, evaluation, and comparison.

- `saved_models/`  
  Saved Keras models (baseline and hypothesis model), exported from the notebook.

## Task Summary

**Goal:** Predict RUL for each engine in FD001.  
**Protocol:**
- **Train:** full run-to-failure sequences → compute an RUL label for each cycle.
- **Test:** sequences are truncated → predict **one RUL per engine** using the **last available window**.

## Approach (Notebook Outline)

1. **Load data + integrity checks**  
   Verify shapes, engine IDs, and cycle ordering.

2. **RUL labeling + capping**  
   Compute `RUL = max_cycle(unit) - cycle` and apply a standard cap to stabilize the target range.

3. **Decision-driven EDA**  
   Use lightweight EDA to support key design choices:
   - window length selection
   - dropping constant / near-constant sensors
   - identifying informative sensors

4. **Leakage-safe split + scaling**  
   Split by **engine ID** (not by rows) to avoid leakage between train and validation.  
   Fit the scaler only on the training split.

5. **Windowing**  
   Convert each engine trajectory into fixed-length sliding windows for supervised learning.  
   Use the **last window per engine** for the official test evaluation.

6. **Baseline CNN**  
   Train a simple 1D CNN as a reference model.

7. **Hypothesis model (Dilated CNN)**  
   Test whether a larger temporal receptive field via **dilated convolutions** improves performance under a fixed window.

## Setup

### Requirements
- Python 3.9+
- numpy
- pandas
- matplotlib
- scikit-learn
- tensorflow (keras)

Install:
```bash
pip install numpy pandas matplotlib scikit-learn tensorflow
