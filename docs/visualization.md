# Visualization Documentation

## Overview

This document explains how to generate, interpret, and customize the evaluation visualizations produced by the LSTM Sine Wave Demixer system. The visualization pipeline creates comprehensive plots that help assess model performance across all target frequencies.

## Table of Contents

1. [Generating Visualizations](#generating-visualizations)
2. [Output Files](#output-files)
3. [Interpreting Plots](#interpreting-plots)
4. [Customization Options](#customization-options)
5. [Examples and Use Cases](#examples-and-use-cases)
6. [Troubleshooting](#troubleshooting)

---

## Generating Visualizations

### Basic Usage

To generate evaluation visualizations, run the evaluation script with a trained model checkpoint:

```bash
python src/eval.py --data data/ --ckpt runs/best.pt --plots-dir plots/
```

### Command-Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--data` | `data/` | Directory containing test dataset |
| `--ckpt` | **Required** | Path to model checkpoint file |
| `--plots-dir` | `plots/` | Output directory for plots |
| `--split` | `test` | Dataset split: 'train' or 'test' |
| `--hidden` | `32` | LSTM hidden size (must match training) |
| `--n-plot-samples` | `2000` | Number of time samples to visualize |

### Example Commands

```bash
# Basic evaluation with default settings
python src/eval.py --data data/ --ckpt runs/best.pt

# Evaluate on training set
python src/eval.py --data data/ --ckpt runs/best.pt --split train

# Custom output directory
python src/eval.py --data data/ --ckpt runs/best.pt --plots-dir results/experiment_1/

# Visualize more samples
python src/eval.py --data data/ --ckpt runs/best.pt --n-plot-samples 5000
```

---

## Output Files

The evaluation process generates two main visualization files:

### 1. `f2_compare.png` - Detailed Single-Frequency Analysis

**Purpose:** Provides in-depth analysis of model performance for the 3 Hz target frequency.

**Components:**
- **Top Panel:** Model predictions vs. ground truth
  - Blue solid line: Ground truth (clean sine wave)
  - Red dashed line: LSTM predictions
  - Orange shaded area: Prediction error
  - Metrics box: MSE, MAE, Max Error

- **Bottom Panel:** Input mixed signal
  - Green line: Mixed signal containing all 4 frequencies
  - Shows the complex input the model must demix

**Filename:** `plots/f2_compare.png`

**Dimensions:** 14" × 10" at 200 DPI

---

### 2. `all_freqs_overlay.png` - Multi-Frequency Performance Grid

**Purpose:** Comprehensive overview comparing model performance across all four target frequencies.

**Layout:** 2×2 grid, one subplot per frequency

**Components:**
- Each subplot shows:
  - Colored solid line: Ground truth for that frequency
  - Black dashed line: LSTM predictions
  - Metrics box: MSE and MAE for that frequency
  - Color-coded by frequency:
    - **1 Hz:** Blue
    - **3 Hz:** Orange
    - **5 Hz:** Green
    - **7 Hz:** Red

- Overall title includes:
  - Average MSE across all frequencies
  - Standard deviation of MSE
  - List of all target frequencies

**Filename:** `plots/all_freqs_overlay.png`

**Dimensions:** 16" × 12" at 200 DPI

---

## Interpreting Plots

### Understanding Metrics

#### Mean Squared Error (MSE)
```
MSE = (1/N) * Σ(prediction - ground_truth)²
```
- **Lower is better** (perfect score = 0.0)
- Sensitive to large errors (squared term)
- Typical good values: < 0.01
- Typical excellent values: < 0.001

#### Mean Absolute Error (MAE)
```
MAE = (1/N) * Σ|prediction - ground_truth|
```
- **Lower is better** (perfect score = 0.0)
- Less sensitive to outliers than MSE
- More interpretable (same units as signal)

#### Max Error
```
Max Error = max(|prediction - ground_truth|)
```
- Shows worst-case prediction
- Useful for identifying failure modes

### What to Look For

#### ✅ **Good Model Performance**

1. **Visual Inspection:**
   - Red dashed line (predictions) closely follows blue solid line (ground truth)
   - Minimal orange shading (error area)
   - Smooth predictions matching sine wave shape

2. **Metrics:**
   - MSE < 0.01
   - MAE < 0.1
   - Consistent performance across all frequencies
   - Low standard deviation in multi-frequency plot

3. **Frequency-Specific:**
   - Similar MSE across all four frequencies
   - No systematic bias toward higher or lower frequencies
   - Clean sine wave extraction from noisy mixed signal

#### ⚠️ **Warning Signs**

1. **Visual Issues:**
   - Large gaps between prediction and ground truth
   - Jagged or noisy predictions
   - Phase shifts or amplitude mismatches
   - Predictions don't follow sine wave pattern

2. **Metric Issues:**
   - MSE > 0.1 (poor performance)
   - Large variation in MSE across frequencies
   - Very high max error values

3. **Systematic Problems:**
   - Model predicts constant values (flat line)
   - Predictions at wrong frequency
   - Model overfits to training data (good train, bad test MSE)

---

## Plot Features and Design

### Enhanced Visualization Features

#### 1. **Error Shading**
The orange shaded area between predictions and ground truth provides immediate visual feedback on prediction accuracy:
- **Thin shading:** Excellent predictions
- **Wide shading:** Poor predictions
- **Uneven shading:** Inconsistent performance

#### 2. **Color Coding**
Consistent color scheme across all plots:
- **Blue:** Ground truth / 1 Hz frequency
- **Red:** LSTM predictions / 7 Hz frequency
- **Orange:** 3 Hz frequency / Error regions
- **Green:** 5 Hz frequency / Mixed input signal

#### 3. **Reference Lines**
- Zero line (gray, horizontal) helps assess signal centering
- Grid lines aid in reading values

#### 4. **Metrics Boxes**
- Color-coded by frequency in grid plot
- Positioned to not obscure data
- Semi-transparent background for readability

---

## Customization Options

### Changing Plot Parameters

#### Modify Number of Samples Plotted

```bash
# Plot first 1000 samples (faster, less detail)
python src/eval.py --data data/ --ckpt runs/best.pt --n-plot-samples 1000

# Plot 10000 samples (slower, more detail)
python src/eval.py --data data/ --ckpt runs/best.pt --n-plot-samples 10000
```

**Recommendation:** 2000 samples (default) provides good balance between detail and clarity.

#### Custom Output Directory

```bash
# Save to experiment-specific directory
python src/eval.py --data data/ --ckpt runs/best.pt --plots-dir results/exp_v2/

# Save to timestamped directory
python src/eval.py --data data/ --ckpt runs/best.pt --plots-dir "plots_$(date +%Y%m%d_%H%M%S)/"
```

### Advanced Customization

To modify plot appearance, edit `src/eval.py`:

#### Change Figure Size

```python
# In plot_single_frequency():
fig, axes = plt.subplots(2, 1, figsize=(14, 10))  # Default

# Make larger:
fig, axes = plt.subplots(2, 1, figsize=(20, 14))
```

#### Change DPI (Resolution)

```python
# In plot_single_frequency() and plot_all_frequencies():
plt.savefig(save_path, dpi=200, bbox_inches='tight')  # Default

# Higher resolution for publications:
plt.savefig(save_path, dpi=300, bbox_inches='tight')

# Lower resolution for quick previews:
plt.savefig(save_path, dpi=100, bbox_inches='tight')
```

#### Modify Color Scheme

```python
# In plot_all_frequencies():
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']  # Default

# Custom colors (e.g., colorblind-friendly):
colors = ['#0173B2', '#DE8F05', '#029E73', '#CC78BC']
```

---

## Examples and Use Cases

### Use Case 1: Model Comparison

**Scenario:** Compare two different models

```bash
# Evaluate Model A
python src/eval.py --data data/ --ckpt runs/model_a.pt --plots-dir plots/model_a/

# Evaluate Model B
python src/eval.py --data data/ --ckpt runs/model_b.pt --plots-dir plots/model_b/

# Compare plots side-by-side
```

**What to compare:**
- MSE values for each frequency
- Visual smoothness of predictions
- Error distribution across time

### Use Case 2: Hyperparameter Analysis

**Scenario:** Analyze effect of different hidden sizes

```bash
# Hidden size 16
python src/eval.py --data data/ --ckpt runs/h16.pt --hidden 16 --plots-dir plots/h16/

# Hidden size 32 (default)
python src/eval.py --data data/ --ckpt runs/h32.pt --hidden 32 --plots-dir plots/h32/

# Hidden size 64
python src/eval.py --data data/ --ckpt runs/h64.pt --hidden 64 --plots-dir plots/h64/
```

**Expected observations:**
- Smaller hidden size: May have higher MSE, simpler predictions
- Larger hidden size: Better fit but risk of overfitting

### Use Case 3: Train vs Test Performance

**Scenario:** Check for overfitting

```bash
# Evaluate on training data
python src/eval.py --data data/ --ckpt runs/best.pt --split train --plots-dir plots/train/

# Evaluate on test data
python src/eval.py --data data/ --ckpt runs/best.pt --split test --plots-dir plots/test/
```

**Analysis:**
- **Good:** Similar MSE on both sets (model generalizes well)
- **Overfitting:** Much lower MSE on train than test
- **Underfitting:** High MSE on both sets

### Use Case 4: Publication-Ready Figures

**Scenario:** Generate high-quality plots for papers

```bash
# Generate plots with more samples and higher resolution
python src/eval.py --data data/ --ckpt runs/best.pt \
    --n-plot-samples 5000 \
    --plots-dir publication_figures/
```

Then edit `src/eval.py` to set `dpi=300` for publication quality.

---

## Interpreting Common Patterns

### Pattern 1: Phase Shift

**Appearance:** Predictions follow the right shape but are shifted left/right

**Meaning:** Model learned the frequency but not the exact phase

**Solution:** Usually acceptable if MSE is low; phase information may not be critical for the application

### Pattern 2: Amplitude Mismatch

**Appearance:** Predictions are too large or too small compared to ground truth

**Meaning:** Model hasn't learned correct scaling

**Solutions:**
- Check target normalization
- Adjust loss function
- Increase training epochs

### Pattern 3: Frequency Confusion

**Appearance:** Predictions oscillate at wrong frequency

**Meaning:** Model confusing different frequency components

**Solutions:**
- Increase model capacity (hidden size)
- Train for more epochs
- Check one-hot encoding is correct

### Pattern 4: Noisy Predictions

**Appearance:** Predictions are jagged, not smooth sine waves

**Meaning:** Model overfitting or unstable

**Solutions:**
- Add regularization (weight decay)
- Reduce model complexity
- Use learning rate scheduling

### Pattern 5: Flat Predictions

**Appearance:** Model predicts constant values or near-zero

**Meaning:** Model failed to train properly

**Solutions:**
- Check learning rate (may be too low or too high)
- Verify data loading is correct
- Check for gradient flow issues
- Ensure hidden state reset is working (critical for L=1)

---

## Troubleshooting

### Problem: Plots Not Generated

**Symptoms:** Script completes but no plot files created

**Solutions:**
1. Check output directory exists and has write permissions:
   ```bash
   ls -la plots/
   mkdir -p plots/
   chmod 755 plots/
   ```

2. Verify checkpoint file exists:
   ```bash
   ls -la runs/best.pt
   ```

3. Check for error messages in output

### Problem: Poor Quality Plots

**Symptoms:** Plots are blurry or pixelated

**Solutions:**
1. Increase DPI in `src/eval.py`:
   ```python
   plt.savefig(save_path, dpi=300, bbox_inches='tight')
   ```

2. Increase figure size:
   ```python
   fig, axes = plt.subplots(2, 1, figsize=(20, 14))
   ```

### Problem: Plots Show No Predictions

**Symptoms:** Only ground truth visible, predictions are flat at zero

**Solutions:**
1. Ensure model was trained:
   ```bash
   # Check checkpoint contains trained weights
   python -c "import torch; print(torch.load('runs/best.pt')['epoch'])"
   ```

2. Verify hidden size matches training:
   ```bash
   python src/eval.py --data data/ --ckpt runs/best.pt --hidden 32
   ```

3. Check for NaN or inf in model weights:
   ```python
   import torch
   ckpt = torch.load('runs/best.pt')
   print(torch.isnan(ckpt['model_state_dict']['fc.weight']).any())
   ```

### Problem: Memory Error

**Symptoms:** Process crashes with "out of memory"

**Solutions:**
1. Reduce number of plot samples:
   ```bash
   python src/eval.py --data data/ --ckpt runs/best.pt --n-plot-samples 1000
   ```

2. Process frequencies one at a time (modify code to loop with smaller batches)

### Problem: Matplotlib Backend Error

**Symptoms:** "UserWarning: Matplotlib is currently using agg" or display errors

**Solutions:**
1. For headless systems (no display):
   ```python
   import matplotlib
   matplotlib.use('Agg')  # Add at top of eval.py
   ```

2. For systems with display:
   ```bash
   # Set backend via environment variable
   export MPLBACKEND=TkAgg
   python src/eval.py --data data/ --ckpt runs/best.pt
   ```

---

## Best Practices

### 1. **Regular Evaluation**
Generate plots after each training run to track progress:
```bash
for epoch in {5,10,15,20}; do
    python src/eval.py --data data/ --ckpt runs/checkpoint_epoch_${epoch}.pt \
        --plots-dir plots/epoch_${epoch}/
done
```

### 2. **Document Experiments**
Keep organized directories:
```
results/
├── experiment_001_baseline/
│   ├── plots/
│   ├── checkpoints/
│   └── config.txt
├── experiment_002_larger_hidden/
│   ├── plots/
│   ├── checkpoints/
│   └── config.txt
```

### 3. **Compare Multiple Checkpoints**
```bash
# Compare best vs latest checkpoint
python src/eval.py --data data/ --ckpt runs/best.pt --plots-dir plots/best/
python src/eval.py --data data/ --ckpt runs/latest.pt --plots-dir plots/latest/
```

### 4. **Version Control Plots**
For important experiments, commit selected plots to version control:
```bash
git add plots/final_model/*.png
git commit -m "Add evaluation plots for final model"
```

---

## Summary

### Quick Reference

| Task | Command |
|------|---------|
| **Basic evaluation** | `python src/eval.py --data data/ --ckpt runs/best.pt` |
| **Custom output dir** | `python src/eval.py ... --plots-dir results/` |
| **More samples** | `python src/eval.py ... --n-plot-samples 5000` |
| **Train set eval** | `python src/eval.py ... --split train` |

### Key Metrics to Monitor

- **Overall MSE:** Should be < 0.01 for good performance
- **Per-frequency MSE:** Should be consistent across all frequencies
- **Visual alignment:** Predictions should closely follow ground truth

### When to Re-evaluate

- After each training run
- When comparing models or hyperparameters
- Before deploying model to production
- When debugging poor performance

---

## Additional Resources

- See `README.md` for general project overview
- See `docs/testing.md` for information about test coverage
- See `docs/error_handling.md` for troubleshooting common issues
- See `docs/ARCHITECTURE.md` for model architecture details

---

**Last Updated:** 2024
**Version:** 1.0
