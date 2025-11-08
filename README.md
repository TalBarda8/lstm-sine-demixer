# LSTM Sine Wave Demixer

An LSTM-based system that extracts clean sine waves from noisy mixed signals. Given a mixed signal S[t] and a one-hot vector C indicating the target frequency, the model outputs the corresponding pure sine wave.

## Overview

This project trains an LSTM model to demix four sine waves (1 Hz, 3 Hz, 5 Hz, 7 Hz) from a noisy mixed signal. The model learns to isolate individual frequency components based on a one-hot encoded target frequency selector.

## Features

- **Dataset Generation**: Creates mixed signals with amplitude and phase noise
- **LSTM Architecture**: Single-layer LSTM with proper state management
- **State Reset**: Prevents temporal leakage between independent samples
- **Evaluation**: Comprehensive MSE metrics and visualization plots
- **Testing**: Unit tests for data generation and model behavior

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Generate Dataset

```bash
python src/data.py --out data/ --fs 1000 --tmax 10 --n-train 40000 --n-test 40000
```

### 2. Train Model

```bash
python src/train.py --data data/ --epochs 20 --batch-size 256 --hidden 32
```

### 3. Evaluate and Generate Plots

```bash
python src/eval.py --data data/ --ckpt runs/best.pt --plots-dir plots/
```

## Project Structure

```
lstm-sine-demixer/
├── src/
│   ├── data.py       # Dataset generation
│   ├── model.py      # LSTM model definition
│   ├── train.py      # Training loop
│   ├── eval.py       # Evaluation and plotting
│   └── utils.py      # Helper functions
├── tests/
│   └── test_shapes_and_reset.py  # Unit tests
├── data/             # Generated datasets
├── runs/             # Model checkpoints
├── plots/            # Output visualizations
└── requirements.txt
```

## Dataset Details

### Signal Generation

- **Frequencies**: f = [1, 3, 5, 7] Hz
- **Time Range**: 0–10 seconds
- **Sampling Rate**: 1000 Hz (10,000 samples)
- **Amplitude Noise**: A_i(t) ~ Uniform(0.8, 1.2)
- **Phase Noise**: φ_i(t) ~ Uniform(0, 2π)

### Mixed Signal

```
S(t) = (1/4) * Σ_i [A_i(t) * sin(2π * f_i * t + φ_i(t))]
```

### Ground Truth

```
Target_i(t) = sin(2π * f_i * t)
```

## Model Architecture

```
Input: [Batch, SeqLen=1, InputDim=5]
  ↓
LSTM: [hidden_size=32, num_layers=1]
  ↓
Linear: [hidden_size → 1]
  ↓
Output: Predicted sine value
```

### Key Design Decisions

- **Sequence Length = 1**: Each sample is processed independently
- **State Reset**: Hidden states reset between samples to prevent temporal leakage
- **Input Format**: [S[t], C1, C2, C3, C4] where C is one-hot encoded frequency
- **Loss Function**: Mean Squared Error (MSE)

## Training

### Hyperparameters

- **Optimizer**: Adam (lr=1e-3, weight_decay=1e-5)
- **Batch Size**: 256
- **Epochs**: 20
- **Scheduler**: ReduceLROnPlateau

### Loss Monitoring

The model tracks both training and test MSE to ensure good generalization:

```
Epoch   1/20 | Train Loss: 0.234567 | Test Loss: 0.235123
Epoch   2/20 | Train Loss: 0.123456 | Test Loss: 0.124567
...
```

## Evaluation

### Metrics

- **Overall MSE**: Mean squared error across all predictions
- **Per-Frequency MSE**: Individual MSE for each target frequency

### Visualizations

1. **f2_compare.png**: Detailed comparison for 3 Hz frequency
   - Predicted vs ground truth
   - Input mixed signal

2. **all_freqs_overlay.png**: Grid view of all four frequencies
   - Individual MSE for each frequency
   - Side-by-side comparisons

## Testing

Run unit tests to verify implementation:

```bash
python tests/test_shapes_and_reset.py
```

Tests cover:
- Data generation shapes
- Model input/output dimensions
- LSTM state reset functionality
- Training loop simulation

## Risk Management

### Temporal Leakage Prevention

The model uses `hidden=None` in forward passes to ensure LSTM states are reset between samples. This prevents the model from learning temporal dependencies between independent samples.

### Overfitting Prevention

- Monitor train/test MSE gap
- Use weight decay (L2 regularization)
- Early stopping via ReduceLROnPlateau scheduler

## Results

Expected performance:
- **Test MSE**: ~0.001-0.01 (depending on noise level)
- **Generalization**: MSE_test ≈ MSE_train

## CLI Reference

### data.py

```bash
python src/data.py [OPTIONS]

Options:
  --out DIR             Output directory (default: data/)
  --fs INT              Sampling rate in Hz (default: 1000)
  --tmax FLOAT          Duration in seconds (default: 10.0)
  --n-train INT         Training samples (default: 40000)
  --n-test INT          Test samples (default: 40000)
  --train-seed INT      Random seed for training (default: 1)
  --test-seed INT       Random seed for test (default: 2)
```

### train.py

```bash
python src/train.py [OPTIONS]

Options:
  --data DIR            Data directory (default: data/)
  --epochs INT          Number of epochs (default: 20)
  --batch-size INT      Batch size (default: 256)
  --hidden INT          LSTM hidden size (default: 32)
  --lr FLOAT            Learning rate (default: 1e-3)
  --weight-decay FLOAT  Weight decay (default: 1e-5)
  --seed INT            Random seed (default: 42)
  --save-dir DIR        Checkpoint directory (default: runs/)
```

### eval.py

```bash
python src/eval.py [OPTIONS]

Options:
  --data DIR            Data directory (default: data/)
  --ckpt PATH           Model checkpoint path (required)
  --plots-dir DIR       Output directory for plots (default: plots/)
  --split STR           Dataset split: train/test (default: test)
  --hidden INT          LSTM hidden size (default: 32)
  --n-plot-samples INT  Number of samples to plot (default: 2000)
```

## License

MIT

## Author

Built for LSTM-based signal demixing research.