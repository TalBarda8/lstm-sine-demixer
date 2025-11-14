# CLI Usage Guide

## Overview

This guide provides comprehensive documentation for using the LSTM Sine Wave Demixer command-line interface (CLI). The project provides three main CLI entry points for data generation, model training, and evaluation.

## Table of Contents

1. [Quick Start](#quick-start)
2. [CLI Entry Points](#cli-entry-points)
3. [Command Reference](#command-reference)
   - [data.py - Dataset Generation](#datapy---dataset-generation)
   - [train.py - Model Training](#trainpy---model-training)
   - [eval.py - Model Evaluation](#evalpy---model-evaluation)
4. [Common Workflows](#common-workflows)
5. [Interpreting Output](#interpreting-output)
6. [Troubleshooting](#troubleshooting)
7. [Best Practices](#best-practices)

---

## Quick Start

### Complete Workflow in 3 Steps

```bash
# Step 1: Generate dataset
python src/data.py --out data/

# Step 2: Train model
python src/train.py --data data/ --epochs 20 --hidden 32

# Step 3: Evaluate model
python src/eval.py --data data/ --ckpt runs/best.pt --plots-dir plots/
```

### Expected Runtime
- **Data generation**: 30-60 seconds (40k train + 40k test samples)
- **Training**: 5-15 minutes (20 epochs, depends on hardware)
- **Evaluation**: 30-60 seconds (includes plot generation)

---

## CLI Entry Points

### 1. `src/data.py` - Dataset Generation

**Purpose**: Generate synthetic mixed sine wave signals for training and testing.

**When to use**:
- Starting a new experiment
- Creating datasets with different parameters
- Generating quick test datasets

### 2. `src/train.py` - Model Training

**Purpose**: Train an LSTM model to demix sine waves from mixed signals.

**When to use**:
- Training a new model
- Hyperparameter tuning
- Reproducing results with specific seeds

### 3. `src/eval.py` - Model Evaluation

**Purpose**: Evaluate trained models and generate visualization plots.

**When to use**:
- After training completes
- Comparing different model checkpoints
- Generating publication-ready plots

---

## Command Reference

### data.py - Dataset Generation

#### Basic Usage

```bash
python src/data.py --out data/
```

#### All Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--out` | str | `data/` | Output directory for datasets |
| `--fs` | int | `1000` | Sampling rate in Hz |
| `--tmax` | float | `10.0` | Signal duration in seconds |
| `--n-train` | int | `40000` | Target number of training samples |
| `--n-test` | int | `40000` | Target number of test samples |
| `--train-seed` | int | `1` | Random seed for training data |
| `--test-seed` | int | `2` | Random seed for test data |

#### Viewing Help

```bash
python src/data.py --help
```

#### Examples

**1. Generate default dataset**
```bash
python src/data.py --out data/
```
- Creates 40k train + 40k test samples
- Sampling rate: 1000 Hz
- Duration: 10 seconds per signal
- Seeds: 1 (train), 2 (test)

**2. Generate smaller dataset for quick experiments**
```bash
python src/data.py --out data/ --n-train 10000 --n-test 5000
```
- Useful for rapid prototyping
- Faster generation (5-10 seconds)
- Smaller file sizes

**3. Generate dataset with longer signals**
```bash
python src/data.py --out data/ --tmax 20.0
```
- Each signal is 20 seconds long
- More training data per signal
- Larger file sizes

**4. Custom seeds for reproducibility**
```bash
python src/data.py --out data/ --train-seed 42 --test-seed 43
```
- Use same seeds to reproduce exact dataset
- Different seeds ensure train/test independence

**5. High-resolution dataset**
```bash
python src/data.py --out data/ --fs 2000
```
- Higher sampling rate
- Better time resolution
- Larger datasets (more samples per signal)

#### Output Files

The command creates three files in the output directory:

1. **train.npz**
   - Training dataset
   - Contains: `X` (features), `y` (targets)

2. **test.npz**
   - Test dataset
   - Contains: `X` (features), `y` (targets)

3. **metadata.npz**
   - Dataset configuration
   - Contains: `fs`, `tmax`, `freqs`, `n_train`, `n_test`, seeds

#### Understanding Output

```
======================================================================
LSTM SINE WAVE DEMIXER - DATASET GENERATION
======================================================================

📊 Configuration:
   Sampling rate:        1000 Hz
   Signal duration:      10.0 s
   Time steps per signal: 10000
   Target frequencies:   [1, 3, 5, 7] Hz
   Output directory:     data/

📈 Dataset sizes:
   Training signals:     1
   Test signals:         1
   Target train samples: ~40,000
   Target test samples:  ~40,000

──────────────────────────────────────────────────────────────────────
⚙️  Generating training data (seed=1)...
   ✓ Training set: 40,000 samples, shape (40000, 5)
⚙️  Generating test data (seed=2)...
   ✓ Test set: 40,000 samples, shape (40000, 5)

──────────────────────────────────────────────────────────────────────
💾 Saving datasets...
   ✓ Train: data/train.npz
   ✓ Test:  data/test.npz
   ✓ Metadata: data/metadata.npz

======================================================================
✅ DATASET GENERATION COMPLETED SUCCESSFULLY
======================================================================

📦 Output Summary:
   Location:      data/
   Train samples: 40,000
   Test samples:  40,000
   Input shape:   5 features

💡 Next steps:
   1. Train a model:  python src/train.py --data data/
   2. View help:      python src/train.py --help
======================================================================
```

---

### train.py - Model Training

#### Basic Usage

```bash
python src/train.py --data data/
```

#### All Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--data` | str | `data/` | Directory containing train.npz and test.npz |
| `--epochs` | int | `20` | Number of training epochs |
| `--batch-size` | int | `256` | Training batch size |
| `--hidden` | int | `32` | LSTM hidden layer size |
| `--lr` | float | `1e-3` | Learning rate for Adam optimizer |
| `--weight-decay` | float | `1e-5` | L2 regularization coefficient |
| `--seed` | int | `42` | Random seed for reproducibility |
| `--save-dir` | str | `runs/` | Directory for saving checkpoints |
| `--num-workers` | int | `0` | Number of DataLoader workers |

#### Viewing Help

```bash
python src/train.py --help
```

#### Examples

**1. Train with default settings (recommended)**
```bash
python src/train.py --data data/
```
- 20 epochs
- Hidden size: 32
- Learning rate: 1e-3
- Saves best model to `runs/best.pt`

**2. Quick training for testing**
```bash
python src/train.py --data data/ --epochs 5 --batch-size 512
```
- Faster training (5 epochs only)
- Larger batches for speed
- Good for checking if everything works

**3. High-performance configuration**
```bash
python src/train.py --data data/ --hidden 64 --epochs 30
```
- Larger model capacity
- More training epochs
- Better accuracy potential

**4. Smaller model for faster training**
```bash
python src/train.py --data data/ --hidden 16 --epochs 15
```
- Fewer parameters
- Faster training
- Good for resource-constrained environments

**5. Custom learning rate**
```bash
python src/train.py --data data/ --lr 1e-2
```
- Higher learning rate
- Faster convergence (but watch for instability)
- May require fewer epochs

**6. Organized experiment tracking**
```bash
python src/train.py --data data/ --save-dir experiments/hidden32_ep20/ --seed 42
```
- Custom save directory
- Specific seed for reproducibility
- Easier to track multiple experiments

**7. Multi-worker data loading (if available)**
```bash
python src/train.py --data data/ --num-workers 4
```
- Faster data loading
- Only on systems with multiple cores
- May not work on all platforms

#### Output Files

The command saves two checkpoint files:

1. **best.pt**
   - Model with lowest test loss
   - Use this for evaluation
   - Contains: model weights, optimizer state, epoch, loss

2. **latest.pt**
   - Most recent checkpoint
   - Updated every epoch
   - Useful for debugging or resuming

#### Understanding Training Output

```
======================================================================
LSTM SINE WAVE DEMIXER - TRAINING
======================================================================

🎲 Random seed set to: 42

──────────────────────────────────────────────────────────────────────
📂 Loading datasets from: data/
Loaded datasets:
  Train: X=(40000, 5), y=(40000,)
  Test:  X=(40000, 5), y=(40000,)
  Metadata: fs=1000, freqs=[1. 3. 5. 7.]

──────────────────────────────────────────────────────────────────────
🏗️  Building model...

📐 Model Configuration:
   Architecture:     SineDemixerLSTM
   Input dimension:  5
   Hidden size:      32
   Output dimension: 1
   Total parameters: 4,033

======================================================================
🚀 TRAINING START
======================================================================

⚙️  Training Configuration:
   Epochs:       20
   Batch size:   256
   Learning rate: 0.001
   Weight decay: 1e-05
   Save directory: runs/

──────────────────────────────────────────────────────────────────────
 Epoch │  Train Loss  │  Test Loss   │  Status
──────────────────────────────────────────────────────────────────────
    1  │  0.01234567  │  0.01245678  │ ✓ New best!
    2  │  0.00987654  │  0.01012345  │ ✓ New best!
    3  │  0.00654321  │  0.00678901  │ ✓ New best!
   ...
   20  │  0.00234567  │  0.00245678  │ ✓ New best!
──────────────────────────────────────────────────────────────────────

======================================================================
✅ TRAINING COMPLETED SUCCESSFULLY
======================================================================

📊 Final Results:
   Best test loss:    0.00245678
   Total epochs:      20
   Model parameters:  4,033

💾 Saved Checkpoints:
   Best model:  runs/best.pt
   Latest:      runs/latest.pt

💡 Next steps:
   1. Evaluate:  python src/eval.py --data data/ --ckpt runs/best.pt
   2. View help: python src/eval.py --help
======================================================================
```

#### What to Look For

**Good training:**
- Loss decreases consistently
- Test loss close to train loss (small gap)
- "✓ New best!" appears regularly
- Final test loss < 0.01

**Potential issues:**
- Loss not decreasing: Learning rate too low or high
- Large train/test gap: Overfitting (reduce hidden size or add regularization)
- Loss = NaN: Learning rate too high or numerical instability

---

### eval.py - Model Evaluation

#### Basic Usage

```bash
python src/eval.py --data data/ --ckpt runs/best.pt
```

#### All Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--data` | str | `data/` | Directory containing dataset files |
| `--ckpt` | str | **REQUIRED** | Path to trained model checkpoint |
| `--plots-dir` | str | `plots/` | Output directory for plots |
| `--split` | str | `test` | Dataset split: 'train' or 'test' |
| `--hidden` | int | `32` | LSTM hidden size (must match training) |
| `--n-plot-samples` | int | `2000` | Number of samples to plot per frequency |

#### Viewing Help

```bash
python src/eval.py --help
```

#### Examples

**1. Evaluate best model (most common)**
```bash
python src/eval.py --data data/ --ckpt runs/best.pt
```
- Uses test set
- Generates plots in `plots/`
- Shows detailed metrics

**2. Check for overfitting**
```bash
# Evaluate on training set
python src/eval.py --data data/ --ckpt runs/best.pt --split train --plots-dir plots/train/

# Compare with test set
python src/eval.py --data data/ --ckpt runs/best.pt --split test --plots-dir plots/test/
```
- If train loss << test loss: overfitting
- If both similar: good generalization

**3. Evaluate model with different hidden size**
```bash
python src/eval.py --data data/ --ckpt experiments/h64/best.pt --hidden 64
```
- **Important**: `--hidden` must match training configuration
- Will fail if mismatch

**4. Generate detailed plots**
```bash
python src/eval.py --data data/ --ckpt runs/best.pt --n-plot-samples 5000
```
- More time samples in plots
- Better visual detail
- Slower generation

**5. Evaluate specific checkpoint**
```bash
python src/eval.py --data data/ --ckpt runs/latest.pt --plots-dir plots/latest/
```
- Compare latest vs best checkpoint
- Useful for debugging

**6. Multiple experiments**
```bash
# Experiment 1
python src/eval.py --data data/ --ckpt exp1/best.pt --plots-dir plots/exp1/

# Experiment 2
python src/eval.py --data data/ --ckpt exp2/best.pt --plots-dir plots/exp2/
```
- Organized plot output
- Easy side-by-side comparison

#### Output Files

The command generates two plot files:

1. **f2_compare.png**
   - Detailed analysis for 3 Hz frequency
   - Shows: predictions vs ground truth, input mixed signal
   - Includes: MSE, MAE, Max Error metrics

2. **all_freqs_overlay.png**
   - Performance comparison for all 4 frequencies
   - 2×2 grid layout
   - Shows: per-frequency metrics, overall statistics

#### Understanding Evaluation Output

```
======================================================================
LSTM SINE WAVE DEMIXER - EVALUATION
======================================================================

Using CPU

──────────────────────────────────────────────────────────────────────
📂 Loading test dataset from: data/
   ✓ Dataset loaded: X=(40000, 5), y=(40000,)

📊 Dataset Configuration:
   Sampling rate:  1000 Hz
   Frequencies:    [1. 3. 5. 7.] Hz
   Split:          test

──────────────────────────────────────────────────────────────────────
🏗️  Creating model...
   ✓ Model created: 4,033 parameters (hidden_size=32)

💾 Loading checkpoint: runs/best.pt
Checkpoint loaded: runs/best.pt (epoch=20, loss=0.002457)

======================================================================
GENERATING PREDICTIONS
======================================================================
✓ Generated 40000 predictions

======================================================================
OVERALL PERFORMANCE METRICS
======================================================================
Dataset: test
Overall MSE: 0.002457
Overall RMSE: 0.049569

======================================================================
FREQUENCY-SPECIFIC ANALYSIS
======================================================================
  1.0 Hz → MSE: 0.002456, MAE: 0.038912
  3.0 Hz → MSE: 0.002458, MAE: 0.039123
  5.0 Hz → MSE: 0.002455, MAE: 0.038876
  7.0 Hz → MSE: 0.002459, MAE: 0.039145

  Creating detailed plot for 3.0 Hz...
✓ Detailed plot saved: plots/f2_compare.png

  Creating multi-frequency comparison grid...
✓ Grid plot saved: plots/all_freqs_overlay.png
  Average MSE across all frequencies: 0.002457

======================================================================
EVALUATION COMPLETED SUCCESSFULLY
======================================================================
Output directory: plots/
Generated plots:
  • f2_compare.png - Detailed analysis for 3 Hz
  • all_freqs_overlay.png - Multi-frequency overview
======================================================================
```

#### Interpreting Metrics

**Mean Squared Error (MSE)**:
- **< 0.001**: Excellent performance
- **0.001 - 0.01**: Good performance
- **0.01 - 0.1**: Acceptable performance
- **> 0.1**: Poor performance

**Mean Absolute Error (MAE)**:
- Average absolute difference between prediction and ground truth
- Easier to interpret than MSE (same units as signal)
- Lower is better

**Per-frequency consistency**:
- MSE should be similar across all frequencies
- Large variation suggests frequency-specific issues

---

## Common Workflows

### Workflow 1: Basic Training Pipeline

```bash
# 1. Generate data
python src/data.py --out data/

# 2. Train model
python src/train.py --data data/ --epochs 20 --hidden 32

# 3. Evaluate
python src/eval.py --data data/ --ckpt runs/best.pt
```

**Use case**: First-time training, standard configuration

---

### Workflow 2: Quick Prototyping

```bash
# 1. Small dataset
python src/data.py --out data/ --n-train 5000 --n-test 2500

# 2. Quick training
python src/train.py --data data/ --epochs 5 --batch-size 512

# 3. Quick eval
python src/eval.py --data data/ --ckpt runs/best.pt --n-plot-samples 1000
```

**Use case**: Testing changes, debugging, rapid iteration

---

### Workflow 3: Hyperparameter Tuning

```bash
# Try different hidden sizes
for h in 16 32 64 128; do
    echo "Training with hidden=$h"
    python src/train.py --data data/ --hidden $h --save-dir runs/h${h}/
    python src/eval.py --data data/ --ckpt runs/h${h}/best.pt --hidden $h --plots-dir plots/h${h}/
done
```

**Use case**: Finding optimal model size

---

### Workflow 4: Reproducibility

```bash
# Set all seeds explicitly
SEED=42

python src/data.py --out data/ --train-seed $SEED --test-seed $((SEED+1))
python src/train.py --data data/ --seed $SEED --save-dir results/seed_${SEED}/
python src/eval.py --data data/ --ckpt results/seed_${SEED}/best.pt
```

**Use case**: Reproducing results, sharing experiments

---

### Workflow 5: Multiple Experiments

```bash
# Experiment 1: Baseline
python src/train.py --data data/ --save-dir exp1_baseline/
python src/eval.py --data data/ --ckpt exp1_baseline/best.pt --plots-dir plots/exp1/

# Experiment 2: Larger model
python src/train.py --data data/ --hidden 64 --save-dir exp2_large/
python src/eval.py --data data/ --ckpt exp2_large/best.pt --hidden 64 --plots-dir plots/exp2/

# Experiment 3: More epochs
python src/train.py --data data/ --epochs 50 --save-dir exp3_long/
python src/eval.py --data data/ --ckpt exp3_long/best.pt --plots-dir plots/exp3/
```

**Use case**: Comparing different configurations

---

## Interpreting Output

### Data Generation Output

**Key information to check**:
1. **Dataset sizes match expectations**
   - Look for "Train samples" and "Test samples"
   - Should match --n-train and --n-test arguments

2. **Output files created**
   - Look for ✓ symbols next to file paths
   - Verify files exist in output directory

3. **No errors or warnings**
   - ⚠️ Warning symbols indicate non-critical issues
   - ❌ Error symbols indicate failures

### Training Output

**Key information to monitor**:
1. **Loss is decreasing**
   - Each epoch should show lower loss (generally)
   - Small fluctuations are normal

2. **"✓ New best!" markers**
   - Indicates test loss improvement
   - Should appear regularly (especially early)
   - If absent for many epochs: convergence or overfitting

3. **Train vs Test loss gap**
   - Small gap (< 2×): Good generalization
   - Large gap (> 5×): Overfitting

4. **Final test loss**
   - Target: < 0.01 for good performance
   - < 0.001 for excellent performance

### Evaluation Output

**Key information to review**:
1. **Overall MSE**
   - Should match or be close to test loss from training
   - If much worse: possible checkpoint mismatch

2. **Per-frequency MSE**
   - Should be similar across all frequencies
   - Large variation: model struggles with specific frequencies

3. **Plots generated**
   - Check that both plots were created
   - Verify file paths in output

4. **Visual inspection**
   - Open generated plots
   - Predictions should closely follow ground truth
   - Minimal orange shading (error) in f2_compare.png

---

## Troubleshooting

### Issue: Command not found

**Symptom**:
```
python: command not found
```

**Solutions**:
1. Try `python3` instead of `python`:
   ```bash
   python3 src/data.py --out data/
   ```

2. Ensure Python is installed:
   ```bash
   python --version  # or python3 --version
   ```

3. Activate virtual environment if using one:
   ```bash
   source venv/bin/activate  # Linux/Mac
   venv\Scripts\activate     # Windows
   ```

---

### Issue: Module not found

**Symptom**:
```
ModuleNotFoundError: No module named 'torch'
```

**Solution**:
Install required dependencies:
```bash
pip install torch numpy matplotlib pandas
```

---

### Issue: Data files not found

**Symptom**:
```
❌ Error loading data: Dataset files not found.
```

**Solution**:
Generate data first:
```bash
python src/data.py --out data/
```

---

### Issue: Hidden size mismatch

**Symptom**:
```
❌ Error loading checkpoint: architecture mismatch
```

**Solution**:
Ensure `--hidden` argument matches training:
```bash
# If you trained with hidden=64
python src/eval.py --data data/ --ckpt runs/best.pt --hidden 64
```

---

### Issue: Training loss is NaN

**Symptom**:
```
Epoch 1/20 | Train Loss: nan | Test Loss: nan
```

**Solutions**:
1. Reduce learning rate:
   ```bash
   python src/train.py --data data/ --lr 1e-4
   ```

2. Check data:
   ```bash
   python -c "import numpy as np; d = np.load('data/train.npz'); print(d['X'].min(), d['X'].max())"
   ```

3. Start fresh:
   ```bash
   rm -rf data/ runs/
   python src/data.py --out data/
   python src/train.py --data data/
   ```

---

### Issue: Training is very slow

**Symptoms**:
- Each epoch takes > 5 minutes
- Progress bar not moving

**Solutions**:
1. Increase batch size:
   ```bash
   python src/train.py --data data/ --batch-size 512
   ```

2. Reduce dataset size:
   ```bash
   python src/data.py --out data/ --n-train 10000 --n-test 5000
   ```

3. Use smaller model:
   ```bash
   python src/train.py --data data/ --hidden 16
   ```

---

### Issue: Plots not generated

**Symptom**:
Evaluation completes but no plot files

**Solutions**:
1. Check output directory exists:
   ```bash
   mkdir -p plots/
   ```

2. Check matplotlib backend:
   ```bash
   python -c "import matplotlib; print(matplotlib.get_backend())"
   ```

3. Set backend explicitly:
   ```bash
   export MPLBACKEND=Agg
   python src/eval.py --data data/ --ckpt runs/best.pt
   ```

---

## Best Practices

### 1. Always Use --help First

When using a command for the first time:
```bash
python src/data.py --help
python src/train.py --help
python src/eval.py --help
```

### 2. Start with Defaults

Default parameters are well-tested:
```bash
python src/data.py --out data/
python src/train.py --data data/
python src/eval.py --data data/ --ckpt runs/best.pt
```

### 3. Use Consistent Seeds

For reproducibility:
```bash
SEED=42
python src/data.py --out data/ --train-seed $SEED --test-seed $((SEED+1))
python src/train.py --data data/ --seed $SEED
```

### 4. Organize Experiments

Use descriptive save directories:
```bash
python src/train.py --data data/ --save-dir experiments/baseline_h32_e20/
python src/train.py --data data/ --hidden 64 --save-dir experiments/large_h64_e20/
```

### 5. Save Command History

Keep a log of commands used:
```bash
# Create experiment log
echo "# Experiment 1" >> experiments.log
echo "python src/train.py --data data/ --hidden 32" >> experiments.log
```

### 6. Check Outputs Before Next Step

Always verify:
- Data generated successfully before training
- Training completed before evaluation
- Checkpoint paths are correct

### 7. Use Small Datasets for Testing

When debugging:
```bash
python src/data.py --out test_data/ --n-train 1000 --n-test 500
python src/train.py --data test_data/ --epochs 2
```

### 8. Compare Multiple Models

Evaluate multiple checkpoints:
```bash
for ckpt in runs/*/best.pt; do
    name=$(basename $(dirname $ckpt))
    python src/eval.py --data data/ --ckpt $ckpt --plots-dir plots/$name/
done
```

---

## Advanced Tips

### Batch Processing

Process multiple configurations:
```bash
#!/bin/bash
for hidden in 16 32 64; do
    for lr in 1e-4 1e-3 1e-2; do
        name="h${hidden}_lr${lr}"
        python src/train.py --data data/ \
            --hidden $hidden \
            --lr $lr \
            --save-dir experiments/$name/

        python src/eval.py --data data/ \
            --ckpt experiments/$name/best.pt \
            --hidden $hidden \
            --plots-dir plots/$name/
    done
done
```

### Performance Monitoring

Track GPU usage during training (if CUDA available):
```bash
# In one terminal
watch -n 1 nvidia-smi

# In another terminal
python src/train.py --data data/
```

### Automated Evaluation

Auto-evaluate after training:
```bash
python src/train.py --data data/ && \
python src/eval.py --data data/ --ckpt runs/best.pt
```

---

## Summary

### Quick Reference Card

| Task | Command |
|------|---------|
| **Generate data** | `python src/data.py --out data/` |
| **Train model** | `python src/train.py --data data/` |
| **Evaluate model** | `python src/eval.py --data data/ --ckpt runs/best.pt` |
| **Quick test** | `python src/data.py --n-train 1000 --n-test 500` |
| **View help** | `python src/<script>.py --help` |

### Default Configurations

| Parameter | Default Value | Range |
|-----------|---------------|-------|
| Sampling rate | 1000 Hz | 100-10000 Hz |
| Signal duration | 10.0 s | 1.0-100.0 s |
| Hidden size | 32 | 8-128 |
| Epochs | 20 | 5-100 |
| Batch size | 256 | 32-1024 |
| Learning rate | 1e-3 | 1e-4 to 1e-2 |

### Performance Targets

| Metric | Good | Excellent |
|--------|------|-----------|
| Test MSE | < 0.01 | < 0.001 |
| Train/Test gap | < 2× | < 1.5× |
| Training time (20 epochs) | < 15 min | < 5 min |

---

## Additional Resources

- **Main Documentation**: `README.md` - Project overview
- **Architecture**: `docs/ARCHITECTURE.md` - Model design details
- **Testing**: `docs/testing.md` - Unit tests and coverage
- **Visualization**: `docs/visualization.md` - Plot interpretation
- **Analysis**: `docs/analysis_summary.md` - Parameter tuning guide

---

**Last Updated:** 2024
**Version:** 1.0
