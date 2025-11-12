"""
Evaluation and plotting for LSTM sine wave demixer.

Generates comparison plots between predicted and target sine waves.
"""

import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader

from model import create_model
from utils import load_checkpoint, compute_mse, get_device


def load_data(data_dir, split='test'):
    """
    Load dataset for evaluation.

    Args:
        data_dir: Directory containing data files
        split: 'train' or 'test'

    Returns:
        X: Input features
        y: Target values
        metadata: Dataset metadata

    Raises:
        FileNotFoundError: If dataset file doesn't exist.
        ValueError: If split is invalid or data is corrupted.
    """
    if split not in ['train', 'test']:
        raise ValueError(f"split must be 'train' or 'test', got '{split}'")

    data_file = os.path.join(data_dir, f'{split}.npz')

    if not os.path.exists(data_file):
        raise FileNotFoundError(f"Dataset file not found: {data_file}")

    try:
        data = np.load(data_file)
    except Exception as e:
        raise RuntimeError(f"Failed to load dataset file (corrupted?): {e}")

    if 'X' not in data or 'y' not in data:
        raise RuntimeError(f"Dataset file missing 'X' or 'y' keys")

    try:
        X = torch.from_numpy(data['X'])
        y = torch.from_numpy(data['y'])
    except Exception as e:
        raise RuntimeError(f"Failed to convert data to tensors: {e}")

    if X.shape[0] == 0:
        raise ValueError("Dataset is empty")

    # Load metadata
    metadata = {}
    metadata_file = os.path.join(data_dir, 'metadata.npz')
    if os.path.exists(metadata_file):
        try:
            metadata = dict(np.load(metadata_file))
        except Exception as e:
            print(f"Warning: Failed to load metadata: {e}")

    return X, y, metadata


def predict(model, X, device, batch_size=256):
    """
    Generate predictions for entire dataset.

    Args:
        model: Trained LSTM model
        X: Input features
        device: torch.device
        batch_size: Batch size for inference

    Returns:
        predictions: Model predictions as numpy array
    """
    model.eval()

    dataset = TensorDataset(X)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    predictions = []

    with torch.no_grad():
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)

            # Reshape for LSTM
            batch_x = batch_x.unsqueeze(1)  # (batch, 1, input_dim)

            # Forward pass
            output, _ = model(batch_x, hidden=None)

            # Collect predictions
            predictions.append(output.squeeze(-1).cpu().numpy())

    predictions = np.concatenate(predictions, axis=0).flatten()

    return predictions


def extract_frequency_data(X, y, freq_idx, n_samples):
    """
    Extract data for a specific frequency from the dataset.

    Args:
        X: Input features (N, 5) where cols are [S[t], C0, C1, C2, C3]
        y: Targets (N,)
        freq_idx: Frequency index (0-3)
        n_samples: Number of time samples to extract

    Returns:
        S_values: Mixed signal values for this frequency
        target_values: Ground truth sine wave
        indices: Indices of extracted samples
    """
    # Find samples where one-hot encoding matches freq_idx
    # One-hot starts at column 1
    one_hot_col = 1 + freq_idx
    mask = X[:, one_hot_col] == 1.0

    indices = np.where(mask)[0][:n_samples]

    S_values = X[indices, 0].numpy()  # First column is S[t]
    target_values = y[indices].numpy()

    return S_values, target_values, indices


def plot_single_frequency(predictions, targets, S_values, freq, fs, save_path):
    """
    Plot comparison for a single frequency.

    Args:
        predictions: Model predictions
        targets: Ground truth targets
        S_values: Mixed signal values
        freq: Frequency value (Hz)
        fs: Sampling rate
        save_path: Path to save plot
    """
    n_samples = len(predictions)
    t = np.arange(n_samples) / fs

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    # Plot 1: Predictions vs Targets
    axes[0].plot(t, targets, 'b-', label='Ground Truth', linewidth=2, alpha=0.7)
    axes[0].plot(t, predictions, 'r--', label='LSTM Prediction', linewidth=1.5)
    axes[0].set_xlabel('Time (s)')
    axes[0].set_ylabel('Amplitude')
    axes[0].set_title(f'LSTM Demixer Output vs Ground Truth (f = {freq} Hz)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot 2: Mixed signal (input)
    axes[1].plot(t, S_values, 'g-', linewidth=1, alpha=0.6)
    axes[1].set_xlabel('Time (s)')
    axes[1].set_ylabel('Amplitude')
    axes[1].set_title(f'Input Mixed Signal S(t)')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Plot saved: {save_path}")
    plt.close()


def plot_all_frequencies(all_predictions, all_targets, freqs, fs, save_path):
    """
    Plot comparison for all frequencies in a grid.

    Args:
        all_predictions: List of predictions for each frequency
        all_targets: List of targets for each frequency
        freqs: List of frequency values
        fs: Sampling rate
        save_path: Path to save plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for i, freq in enumerate(freqs):
        predictions = all_predictions[i]
        targets = all_targets[i]

        n_samples = len(predictions)
        t = np.arange(n_samples) / fs

        axes[i].plot(t, targets, 'b-', label='Ground Truth', linewidth=2, alpha=0.7)
        axes[i].plot(t, predictions, 'r--', label='Prediction', linewidth=1.5)
        axes[i].set_xlabel('Time (s)')
        axes[i].set_ylabel('Amplitude')
        axes[i].set_title(f'Frequency: {freq} Hz')
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)

        # Compute MSE for this frequency
        mse = compute_mse(predictions, targets)
        axes[i].text(0.02, 0.98, f'MSE: {mse:.6f}',
                    transform=axes[i].transAxes,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.suptitle('LSTM Sine Demixer: All Frequencies', fontsize=14, y=1.00)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Plot saved: {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Evaluate LSTM sine wave demixer')
    parser.add_argument('--data', type=str, default='data/', help='Data directory')
    parser.add_argument('--ckpt', type=str, required=True, help='Model checkpoint path')
    parser.add_argument('--plots-dir', type=str, default='plots/', help='Output directory for plots')
    parser.add_argument('--split', type=str, default='test', choices=['train', 'test'], help='Dataset split')
    parser.add_argument('--hidden', type=int, default=32, help='LSTM hidden size')
    parser.add_argument('--n-plot-samples', type=int, default=2000, help='Number of samples to plot')

    args = parser.parse_args()

    # Validate arguments
    if args.hidden <= 0:
        print(f"Error: hidden size must be positive, got {args.hidden}")
        return 1
    if args.n_plot_samples <= 0:
        print(f"Error: n_plot_samples must be positive, got {args.n_plot_samples}")
        return 1

    # Create output directory
    try:
        os.makedirs(args.plots_dir, exist_ok=True)
    except PermissionError:
        print(f"Error: Permission denied to create directory: {args.plots_dir}")
        return 1
    except Exception as e:
        print(f"Error: Failed to create plots directory: {e}")
        return 1

    # Get device
    device = get_device()

    # Load data
    try:
        print(f"Loading {args.split} dataset...")
        X, y, metadata = load_data(args.data, split=args.split)
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        print(f"Error loading data: {e}")
        return 1

    print(f"Dataset: X={X.shape}, y={y.shape}")

    # Extract metadata
    fs = int(metadata.get('fs', 1000))
    freqs = metadata.get('freqs', [1.0, 3.0, 5.0, 7.0])

    print(f"Sampling rate: {fs} Hz")
    print(f"Frequencies: {freqs} Hz")

    # Create model
    input_dim = X.shape[1]
    model = create_model(
        input_dim=input_dim,
        hidden_size=args.hidden,
        num_layers=1,
        output_dim=1
    )
    model = model.to(device)

    # Load checkpoint
    try:
        print(f"\nLoading checkpoint: {args.ckpt}")
        load_checkpoint(model, optimizer=None, path=args.ckpt)
    except (FileNotFoundError, RuntimeError) as e:
        print(f"Error loading checkpoint: {e}")
        return 1

    # Generate predictions
    print(f"\nGenerating predictions...")
    predictions = predict(model, X, device)

    # Compute overall MSE
    overall_mse = compute_mse(predictions, y.numpy())
    print(f"\nOverall MSE on {args.split} set: {overall_mse:.6f}")

    # Extract and plot data for each frequency
    print(f"\nGenerating plots...")

    all_predictions = []
    all_targets = []

    for freq_idx, freq in enumerate(freqs):
        S_vals, target_vals, indices = extract_frequency_data(
            X, y, freq_idx, args.n_plot_samples
        )

        pred_vals = predictions[indices]

        # Compute MSE for this frequency
        freq_mse = compute_mse(pred_vals, target_vals)
        print(f"  Frequency {freq} Hz: MSE = {freq_mse:.6f}")

        all_predictions.append(pred_vals)
        all_targets.append(target_vals)

        # Plot individual frequency (e.g., f2 = 3 Hz)
        if freq == 3.0:
            plot_path = os.path.join(args.plots_dir, 'f2_compare.png')
            plot_single_frequency(pred_vals, target_vals, S_vals, freq, fs, plot_path)

    # Plot all frequencies in grid
    all_freq_path = os.path.join(args.plots_dir, 'all_freqs_overlay.png')
    plot_all_frequencies(all_predictions, all_targets, freqs, fs, all_freq_path)

    print(f"\nEvaluation completed!")
    print(f"Plots saved to: {args.plots_dir}")

    return 0


if __name__ == '__main__':
    import sys
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nEvaluation interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
