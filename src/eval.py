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
    Plot detailed comparison for a single frequency.

    Creates a two-panel figure showing:
    1. Model predictions vs ground truth with error metrics
    2. Input mixed signal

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

    # Compute metrics
    mse = compute_mse(predictions, targets)
    mae = np.mean(np.abs(predictions - targets))
    max_error = np.max(np.abs(predictions - targets))

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # Plot 1: Predictions vs Targets with enhanced styling
    axes[0].plot(t, targets, 'b-', label='Ground Truth (Clean Sine Wave)',
                linewidth=2.5, alpha=0.8)
    axes[0].plot(t, predictions, 'r--', label='LSTM Prediction',
                linewidth=2, alpha=0.9)

    # Add error shading
    axes[0].fill_between(t, predictions, targets, alpha=0.2, color='orange',
                        label='Prediction Error')

    axes[0].set_xlabel('Time (seconds)', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Amplitude', fontsize=12, fontweight='bold')
    axes[0].set_title(f'LSTM Sine Wave Demixer: Detailed Results for {freq} Hz',
                     fontsize=14, fontweight='bold', pad=15)
    axes[0].legend(loc='upper right', fontsize=10, framealpha=0.9)
    axes[0].grid(True, alpha=0.3, linestyle='--')

    # Add metrics textbox
    metrics_text = f'MSE: {mse:.6f}\nMAE: {mae:.6f}\nMax Error: {max_error:.6f}'
    axes[0].text(0.02, 0.98, metrics_text,
                transform=axes[0].transAxes,
                fontsize=10,
                verticalalignment='top',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue',
                         alpha=0.8, edgecolor='navy'))

    # Plot 2: Mixed signal (input) with enhanced styling
    axes[1].plot(t, S_values, color='darkgreen', linewidth=1.5, alpha=0.7,
                label='Mixed Signal (4 frequencies combined)')
    axes[1].axhline(y=0, color='k', linestyle='-', linewidth=0.5, alpha=0.3)

    axes[1].set_xlabel('Time (seconds)', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Amplitude', fontsize=12, fontweight='bold')
    axes[1].set_title('Input Mixed Signal S(t) - Contains 1Hz, 3Hz, 5Hz, 7Hz Components',
                     fontsize=12, fontweight='bold', pad=10)
    axes[1].legend(loc='upper right', fontsize=10, framealpha=0.9)
    axes[1].grid(True, alpha=0.3, linestyle='--')

    # Add overall title
    fig.suptitle(f'Frequency-Specific Demixing Analysis: {freq} Hz Target',
                fontsize=16, fontweight='bold', y=0.995)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    print(f"✓ Detailed plot saved: {save_path}")
    plt.close()


def plot_all_frequencies(all_predictions, all_targets, freqs, fs, save_path):
    """
    Plot comparison grid for all frequencies.

    Creates a 2x2 grid showing model performance across all target frequencies
    with individual MSE metrics for each.

    Args:
        all_predictions: List of predictions for each frequency
        all_targets: List of targets for each frequency
        freqs: List of frequency values
        fs: Sampling rate
        save_path: Path to save plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    # Color scheme for each frequency
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']  # Blue, Orange, Green, Red

    overall_mse = []

    for i, freq in enumerate(freqs):
        predictions = all_predictions[i]
        targets = all_targets[i]

        n_samples = len(predictions)
        t = np.arange(n_samples) / fs

        # Plot with distinct colors for each frequency
        axes[i].plot(t, targets, color=colors[i], linestyle='-',
                    label='Ground Truth', linewidth=2.5, alpha=0.8)
        axes[i].plot(t, predictions, 'k--', label='LSTM Prediction',
                    linewidth=2, alpha=0.7)

        # Add zero line for reference
        axes[i].axhline(y=0, color='gray', linestyle='-', linewidth=0.5, alpha=0.4)

        axes[i].set_xlabel('Time (seconds)', fontsize=11, fontweight='bold')
        axes[i].set_ylabel('Amplitude', fontsize=11, fontweight='bold')
        axes[i].set_title(f'Target Frequency: {freq} Hz',
                         fontsize=13, fontweight='bold', pad=10)
        axes[i].legend(loc='upper right', fontsize=9, framealpha=0.9)
        axes[i].grid(True, alpha=0.3, linestyle='--', linewidth=0.5)

        # Compute metrics for this frequency
        mse = compute_mse(predictions, targets)
        mae = np.mean(np.abs(predictions - targets))
        overall_mse.append(mse)

        # Enhanced metrics display
        metrics_text = f'MSE: {mse:.6f}\nMAE: {mae:.6f}'
        axes[i].text(0.02, 0.98, metrics_text,
                    transform=axes[i].transAxes,
                    fontsize=10,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round,pad=0.5',
                             facecolor='lightyellow',
                             alpha=0.9,
                             edgecolor=colors[i],
                             linewidth=2))

    # Calculate and display overall statistics
    avg_mse = np.mean(overall_mse)
    std_mse = np.std(overall_mse)

    # Add comprehensive title with overall metrics
    title = f'LSTM Sine Wave Demixer: Multi-Frequency Performance Overview\n'
    title += f'Average MSE: {avg_mse:.6f} ± {std_mse:.6f} | All frequencies: {freqs} Hz'
    plt.suptitle(title, fontsize=15, fontweight='bold', y=0.995)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    print(f"✓ Grid plot saved: {save_path}")
    print(f"  Average MSE across all frequencies: {avg_mse:.6f}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate trained LSTM model and generate visualization plots',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate best model on test set (most common)
  python eval.py --data data/ --ckpt runs/best.pt --plots-dir plots/

  # Evaluate on training set to check for overfitting
  python eval.py --data data/ --ckpt runs/best.pt --split train --plots-dir plots/train/

  # Evaluate with custom hidden size (must match training)
  python eval.py --data data/ --ckpt runs/best.pt --hidden 64

  # Generate plots with more samples for detailed analysis
  python eval.py --data data/ --ckpt runs/best.pt --n-plot-samples 5000

  # Evaluate specific checkpoint
  python eval.py --data data/ --ckpt runs/latest.pt --plots-dir plots/latest/

Output:
  - f2_compare.png:        Detailed analysis for 3 Hz frequency
  - all_freqs_overlay.png: Performance comparison for all frequencies
  - Console metrics:       MSE, MAE, RMSE for overall and per-frequency performance

Notes:
  - Ensure --hidden matches the value used during training
  - Larger --n-plot-samples gives more detail but takes longer
  - Use --split train to check for overfitting (compare with test results)
        """)

    parser.add_argument(
        '--data', type=str, default='data/',
        help='Directory containing dataset files (default: data/)')

    parser.add_argument(
        '--ckpt', type=str, required=True,
        help='Path to trained model checkpoint (e.g., runs/best.pt). REQUIRED.')

    parser.add_argument(
        '--plots-dir', type=str, default='plots/',
        help='Output directory for generated plots (default: plots/)')

    parser.add_argument(
        '--split', type=str, default='test', choices=['train', 'test'],
        help='Dataset split to evaluate: "train" or "test" (default: test)')

    parser.add_argument(
        '--hidden', type=int, default=32,
        help='LSTM hidden size - MUST match training config (default: 32)')

    parser.add_argument(
        '--n-plot-samples', type=int, default=2000,
        help='Number of time samples to plot per frequency (default: 2000). More = detailed but slower.')

    parser.add_argument(
        '--use-gpu', type=str, default='auto',
        help='GPU usage mode (default: auto). Options: auto (auto-detect best device), '
             'cuda (force CUDA), mps (force Apple Silicon), cpu (force CPU), yes (same as auto), no (force CPU).')

    args = parser.parse_args()

    # Validate arguments (Security: Input validation)
    try:
        # Validate hidden size
        if args.hidden <= 0:
            raise ValueError(f"hidden size must be positive, got {args.hidden}")
        if args.hidden > 10000:
            raise ValueError(f"hidden size too large (max 10000), got {args.hidden}")

        # Validate n_plot_samples
        if args.n_plot_samples <= 0:
            raise ValueError(f"n_plot_samples must be positive, got {args.n_plot_samples}")
        if args.n_plot_samples > 1000000:
            raise ValueError(f"n_plot_samples too large (max 1M), got {args.n_plot_samples}")

        # Validate split
        if args.split not in ['train', 'test']:
            raise ValueError(f"split must be 'train' or 'test', got '{args.split}'")

        # Security: Validate paths (prevent path traversal)
        if '..' in args.data or '..' in args.plots_dir or '..' in args.ckpt:
            print(f"Warning: Paths contain '..' which may be a security risk")
            print(f"  Data path: {os.path.abspath(args.data)}")
            print(f"  Plots path: {os.path.abspath(args.plots_dir)}")
            print(f"  Checkpoint path: {os.path.abspath(args.ckpt)}")

        # Validate checkpoint path exists
        if not os.path.exists(args.ckpt):
            raise ValueError(f"Checkpoint file not found: {args.ckpt}")

        # Validate use-gpu argument
        valid_gpu_options = ['auto', 'cuda', 'mps', 'cpu', 'yes', 'no']
        if args.use_gpu.lower() not in valid_gpu_options:
            raise ValueError(
                f"Invalid --use-gpu option: '{args.use_gpu}'. "
                f"Valid options: {', '.join(valid_gpu_options)}"
            )

    except ValueError as e:
        print(f"Error: Invalid argument - {e}")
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

    # Print header
    print(f"\n{'='*70}")
    print(f"LSTM SINE WAVE DEMIXER - EVALUATION")
    print(f"{'='*70}")

    # Get device
    device = get_device(args.use_gpu)

    # Load data
    print(f"\n{'─'*70}")
    print(f"📂 Loading {args.split} dataset from: {args.data}")
    try:
        X, y, metadata = load_data(args.data, split=args.split)
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        print(f"\n❌ Error loading data: {e}")
        print(f"\n💡 Hint: Ensure dataset exists at: {args.data}")
        return 1

    print(f"   ✓ Dataset loaded: X={X.shape}, y={y.shape}")

    # Extract metadata
    fs = int(metadata.get('fs', 1000))
    freqs = metadata.get('freqs', [1.0, 3.0, 5.0, 7.0])

    print(f"\n📊 Dataset Configuration:")
    print(f"   Sampling rate:  {fs} Hz")
    print(f"   Frequencies:    {freqs} Hz")
    print(f"   Split:          {args.split}")

    # Create model
    print(f"\n{'─'*70}")
    print(f"🏗️  Creating model...")
    input_dim = X.shape[1]
    model = create_model(
        input_dim=input_dim,
        hidden_size=args.hidden,
        num_layers=1,
        output_dim=1
    )
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"   ✓ Model created: {n_params:,} parameters (hidden_size={args.hidden})")

    # Load checkpoint
    try:
        print(f"\n💾 Loading checkpoint: {args.ckpt}")
        load_checkpoint(model, optimizer=None, path=args.ckpt)
    except (FileNotFoundError, RuntimeError) as e:
        print(f"\n❌ Error loading checkpoint: {e}")
        print(f"\n💡 Hint: Ensure checkpoint exists and --hidden matches training configuration")
        return 1

    # Generate predictions
    print(f"\n{'='*70}")
    print(f"GENERATING PREDICTIONS")
    print(f"{'='*70}")
    predictions = predict(model, X, device)
    print(f"✓ Generated {len(predictions)} predictions")

    # Compute overall MSE
    overall_mse = compute_mse(predictions, y.numpy())
    print(f"\n{'='*70}")
    print(f"OVERALL PERFORMANCE METRICS")
    print(f"{'='*70}")
    print(f"Dataset: {args.split}")
    print(f"Overall MSE: {overall_mse:.6f}")
    print(f"Overall RMSE: {np.sqrt(overall_mse):.6f}")

    # Extract and plot data for each frequency
    print(f"\n{'='*70}")
    print(f"FREQUENCY-SPECIFIC ANALYSIS")
    print(f"{'='*70}")

    all_predictions = []
    all_targets = []

    for freq_idx, freq in enumerate(freqs):
        S_vals, target_vals, indices = extract_frequency_data(
            X, y, freq_idx, args.n_plot_samples
        )

        pred_vals = predictions[indices]

        # Compute metrics for this frequency
        freq_mse = compute_mse(pred_vals, target_vals)
        freq_mae = np.mean(np.abs(pred_vals - target_vals))

        print(f"  {freq} Hz → MSE: {freq_mse:.6f}, MAE: {freq_mae:.6f}")

        all_predictions.append(pred_vals)
        all_targets.append(target_vals)

        # Plot individual frequency (f2 = 3 Hz for detailed analysis)
        if freq == 3.0:
            plot_path = os.path.join(args.plots_dir, 'f2_compare.png')
            print(f"\n  Creating detailed plot for {freq} Hz...")
            plot_single_frequency(pred_vals, target_vals, S_vals, freq, fs, plot_path)

    # Plot all frequencies in grid
    print(f"\n  Creating multi-frequency comparison grid...")
    all_freq_path = os.path.join(args.plots_dir, 'all_freqs_overlay.png')
    plot_all_frequencies(all_predictions, all_targets, freqs, fs, all_freq_path)

    print(f"\n{'='*70}")
    print(f"EVALUATION COMPLETED SUCCESSFULLY")
    print(f"{'='*70}")
    print(f"Output directory: {args.plots_dir}")
    print(f"Generated plots:")
    print(f"  • f2_compare.png - Detailed analysis for 3 Hz")
    print(f"  • all_freqs_overlay.png - Multi-frequency overview")
    print(f"{'='*70}\n")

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
