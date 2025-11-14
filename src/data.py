"""
Dataset generation for LSTM sine wave demixer.

This module provides functionality to generate synthetic mixed sine wave signals
with controlled amplitude and phase noise. It creates training and test datasets
with ground truth targets for evaluating the LSTM model's ability to extract
individual frequency components from mixed signals.

Classes:
    SineWaveDataset: Generator for mixed sine wave signals with noise.

Functions:
    main: CLI entry point for dataset generation.
"""

import argparse
import os

import numpy as np


class SineWaveDataset:
    """
    Generate mixed sine wave signals with noise.

    This class generates synthetic mixed signals composed of 4 sine waves
    with random amplitude and phase variations. Each mixed signal is created
    by averaging four sinusoidal components with frequencies [1, 3, 5, 7] Hz.

    Attributes:
        fs (int): Sampling rate in Hz.
        tmax (float): Duration of signal in seconds.
        freqs (np.ndarray): Array of base frequencies [1.0, 3.0, 5.0, 7.0] Hz.
        n_freqs (int): Number of frequency components (4).
        n_samples (int): Number of time samples per signal.
        t (np.ndarray): Time array for signal generation.
    """

    def __init__(self, fs=1000, tmax=10.0, seed=None):
        """
        Initialize the sine wave dataset generator.

        Args:
            fs (int, optional): Sampling rate in Hz. Defaults to 1000.
            tmax (float, optional): Duration in seconds. Defaults to 10.0.
            seed (int, optional): Random seed for reproducibility. Defaults to None.

        Raises:
            ValueError: If fs or tmax are invalid.
            TypeError: If arguments are not numeric types.
        """
        # Validate fs
        if not isinstance(fs, (int, float)):
            raise TypeError(f"Sampling rate must be numeric, got {type(fs).__name__}")
        if fs <= 0:
            raise ValueError(f"Sampling rate must be positive, got {fs}")
        if fs < 10:
            raise ValueError(f"Sampling rate too low (< 10 Hz), got {fs}")

        # Validate tmax
        if not isinstance(tmax, (int, float)):
            raise TypeError(f"Duration must be numeric, got {type(tmax).__name__}")
        if tmax <= 0:
            raise ValueError(f"Duration must be positive, got {tmax}")
        if tmax > 1000:
            raise ValueError(f"Duration too large (> 1000 s), got {tmax}")

        # Validate seed if provided
        if seed is not None and not isinstance(seed, int):
            raise TypeError(f"Seed must be an integer, got {type(seed).__name__}")

        self.fs = int(fs)
        self.tmax = float(tmax)
        self.freqs = np.array([1.0, 3.0, 5.0, 7.0])  # Hz
        self.n_freqs = len(self.freqs)
        self.n_samples = int(fs * tmax)

        if self.n_samples == 0:
            raise ValueError(f"Number of samples is 0. Check fs={fs} and tmax={tmax}")

        self.t = np.linspace(0, tmax, self.n_samples, endpoint=False)

        if seed is not None:
            np.random.seed(seed)

    def generate_single_signal(self):
        """
        Generate one mixed signal S(t) and ground truth targets.

        Returns:
            S: Mixed signal, shape (n_samples,)
            targets: Ground truth sine waves, shape (n_freqs, n_samples)
        """
        # Generate noisy components
        S = np.zeros(self.n_samples)
        targets = np.zeros((self.n_freqs, self.n_samples))

        for i, freq in enumerate(self.freqs):
            # Random amplitude and phase
            A = np.random.uniform(0.8, 1.2)
            phi = np.random.uniform(0, 2 * np.pi)

            # Noisy component
            noisy_component = A * np.sin(2 * np.pi * freq * self.t + phi)
            S += noisy_component / 4.0  # Average of 4 components

            # Ground truth (clean sine wave)
            targets[i] = np.sin(2 * np.pi * freq * self.t)

        return S, targets

    def create_dataset(self, n_signals):
        """
        Create dataset with multiple signals.

        Each sample is (S[t], C) -> Target[t] where:
        - S[t] is the mixed signal at time t
        - C is one-hot vector indicating target frequency
        - Target[t] is the clean sine wave for that frequency

        Args:
            n_signals: Number of mixed signals to generate

        Returns:
            X: Input features, shape (n_samples, 5)
               [S[t], C1, C2, C3, C4]
            y: Targets, shape (n_samples,)

        Raises:
            ValueError: If n_signals is invalid.
            TypeError: If n_signals is not an integer.
        """
        # Validate n_signals
        if not isinstance(n_signals, int):
            raise TypeError(f"n_signals must be an integer, got {type(n_signals).__name__}")
        if n_signals <= 0:
            raise ValueError(f"n_signals must be positive, got {n_signals}")
        if n_signals > 1000000:
            raise ValueError(f"n_signals too large (> 1M), got {n_signals}. This may cause memory issues.")

        X_list = []
        y_list = []

        for _ in range(n_signals):
            S, targets = self.generate_single_signal()

            # Create samples for each frequency
            for freq_idx in range(self.n_freqs):
                # One-hot encoding for frequency
                C = np.zeros(self.n_freqs)
                C[freq_idx] = 1.0

                # Create input: [S[t], C1, C2, C3, C4] for each time step
                for t_idx in range(self.n_samples):
                    input_vec = np.concatenate([[S[t_idx]], C])
                    X_list.append(input_vec)
                    y_list.append(targets[freq_idx, t_idx])

        X = np.array(X_list, dtype=np.float32)
        y = np.array(y_list, dtype=np.float32)

        # Validate output shapes
        expected_samples = n_signals * self.n_freqs * self.n_samples
        if X.shape[0] != expected_samples:
            raise RuntimeError(
                f"Dataset generation failed: expected {expected_samples} samples, "
                f"got {X.shape[0]}"
            )

        return X, y


def main():
    parser = argparse.ArgumentParser(
        description='Generate synthetic sine wave dataset for LSTM demixer training',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate default dataset (40k train + 40k test samples)
  python data.py --out data/

  # Generate smaller dataset for quick experiments
  python data.py --out data/ --n-train 10000 --n-test 5000

  # Generate dataset with longer signal duration
  python data.py --out data/ --tmax 20.0

  # Generate dataset with custom seeds for reproducibility
  python data.py --out data/ --train-seed 42 --test-seed 43

Notes:
  - Output files: train.npz, test.npz, metadata.npz
  - Signal frequencies: 1Hz, 3Hz, 5Hz, 7Hz (fixed)
  - Each sample contains: [mixed_signal, one-hot_encoding] -> target_frequency
        """)

    parser.add_argument(
        '--out', type=str, default='data/',
        help='Output directory for generated datasets (default: data/)')

    parser.add_argument(
        '--fs', type=int, default=1000,
        help='Sampling rate in Hz (default: 1000). Higher values increase time resolution.')

    parser.add_argument(
        '--tmax', type=float, default=10.0,
        help='Signal duration in seconds (default: 10.0). Longer signals provide more training data per signal.')

    parser.add_argument(
        '--n-train', type=int, default=40000,
        help='Target number of training samples (default: 40000). Actual count may vary slightly.')

    parser.add_argument(
        '--n-test', type=int, default=40000,
        help='Target number of test samples (default: 40000). Actual count may vary slightly.')

    parser.add_argument(
        '--train-seed', type=int, default=1,
        help='Random seed for training data generation (default: 1). Use same seed for reproducibility.')

    parser.add_argument(
        '--test-seed', type=int, default=2,
        help='Random seed for test data generation (default: 2). Should differ from train-seed.')

    args = parser.parse_args()

    # Validate arguments (Security: Input validation)
    try:
        # Validate sampling rate
        if args.fs <= 0:
            raise ValueError(f"Sampling rate must be positive, got {args.fs}")
        if args.fs > 1000000:  # 1 MHz limit
            raise ValueError(f"Sampling rate too high (max 1MHz), got {args.fs}")

        # Validate duration
        if args.tmax <= 0:
            raise ValueError(f"Duration must be positive, got {args.tmax}")
        if args.tmax > 3600:  # 1 hour limit
            raise ValueError(f"Duration too long (max 1 hour), got {args.tmax}")

        # Validate sample counts
        if args.n_train <= 0:
            raise ValueError(f"Number of training samples must be positive, got {args.n_train}")
        if args.n_test <= 0:
            raise ValueError(f"Number of test samples must be positive, got {args.n_test}")
        if args.n_train > 10000000:  # 10M limit
            raise ValueError(f"Too many training samples (max 10M), got {args.n_train}")
        if args.n_test > 10000000:  # 10M limit
            raise ValueError(f"Too many test samples (max 10M), got {args.n_test}")

        # Validate seeds (prevent negative seeds)
        if args.train_seed < 0:
            raise ValueError(f"Training seed must be non-negative, got {args.train_seed}")
        if args.test_seed < 0:
            raise ValueError(f"Test seed must be non-negative, got {args.test_seed}")

        # Security: Validate output path (prevent path traversal)
        output_path = os.path.abspath(args.out)
        if '..' in args.out or args.out.startswith('/'):
            print(f"Warning: Output path contains suspicious characters")
            user_input = input(f"Use path '{output_path}'? (y/n): ")
            if user_input.lower() != 'y':
                raise ValueError("Output path rejected by user")

    except ValueError as e:
        print(f"Error: Invalid argument - {e}")
        return 1

    # Create output directory
    try:
        os.makedirs(args.out, exist_ok=True)
    except PermissionError:
        print(f"Error: Permission denied to create directory: {args.out}")
        return 1
    except Exception as e:
        print(f"Error: Failed to create output directory: {e}")
        return 1

    # Calculate number of signals needed
    # Each signal generates n_samples * n_freqs samples
    n_freqs = 4
    samples_per_signal = int(args.fs * args.tmax) * n_freqs
    n_train_signals = max(1, args.n_train // samples_per_signal)
    n_test_signals = max(1, args.n_test // samples_per_signal)

    print(f"\n{'='*70}")
    print(f"LSTM SINE WAVE DEMIXER - DATASET GENERATION")
    print(f"{'='*70}")
    print(f"\n📊 Configuration:")
    print(f"   Sampling rate:        {args.fs} Hz")
    print(f"   Signal duration:      {args.tmax} s")
    print(f"   Time steps per signal: {int(args.fs * args.tmax)}")
    print(f"   Target frequencies:   [1, 3, 5, 7] Hz")
    print(f"   Output directory:     {args.out}")
    print(f"\n📈 Dataset sizes:")
    print(f"   Training signals:     {n_train_signals}")
    print(f"   Test signals:         {n_test_signals}")
    print(f"   Target train samples: ~{args.n_train:,}")
    print(f"   Target test samples:  ~{args.n_test:,}")

    # Generate training data
    try:
        print(f"\n{'─'*70}")
        print(f"⚙️  Generating training data (seed={args.train_seed})...")
        train_dataset = SineWaveDataset(fs=args.fs, tmax=args.tmax, seed=args.train_seed)
        X_train, y_train = train_dataset.create_dataset(n_train_signals)
        print(f"   ✓ Training set: {X_train.shape[0]:,} samples, shape {X_train.shape}")
    except (ValueError, TypeError, MemoryError) as e:
        print(f"Error: Failed to generate training data - {e}")
        return 1
    except Exception as e:
        print(f"Error: Unexpected error during training data generation - {e}")
        return 1

    # Generate test data
    try:
        print(f"⚙️  Generating test data (seed={args.test_seed})...")
        test_dataset = SineWaveDataset(fs=args.fs, tmax=args.tmax, seed=args.test_seed)
        X_test, y_test = test_dataset.create_dataset(n_test_signals)
        print(f"   ✓ Test set: {X_test.shape[0]:,} samples, shape {X_test.shape}")
    except (ValueError, TypeError, MemoryError) as e:
        print(f"Error: Failed to generate test data - {e}")
        return 1
    except Exception as e:
        print(f"Error: Unexpected error during test data generation - {e}")
        return 1

    # Save datasets
    train_file = os.path.join(args.out, 'train.npz')
    test_file = os.path.join(args.out, 'test.npz')

    try:
        print(f"\n{'─'*70}")
        print(f"💾 Saving datasets...")
        np.savez(train_file, X=X_train, y=y_train)
        np.savez(test_file, X=X_test, y=y_test)
        print(f"   ✓ Train: {train_file}")
        print(f"   ✓ Test:  {test_file}")
    except PermissionError:
        print(f"Error: Permission denied to write files in: {args.out}")
        return 1
    except OSError as e:
        print(f"Error: Failed to save dataset files (disk full?): {e}")
        return 1
    except Exception as e:
        print(f"Error: Failed to save datasets - {e}")
        return 1

    # Save metadata
    try:
        metadata = {
            'fs': args.fs,
            'tmax': args.tmax,
            'freqs': [1.0, 3.0, 5.0, 7.0],
            'n_train': X_train.shape[0],
            'n_test': X_test.shape[0],
            'train_seed': args.train_seed,
            'test_seed': args.test_seed
        }

        metadata_file = os.path.join(args.out, 'metadata.npz')
        np.savez(metadata_file, **metadata)
        print(f"   ✓ Metadata: {metadata_file}")
    except Exception as e:
        print(f"   ⚠️  Warning: Failed to save metadata - {e}")
        # Not a critical error, continue

    # Summary
    print(f"\n{'='*70}")
    print(f"✅ DATASET GENERATION COMPLETED SUCCESSFULLY")
    print(f"{'='*70}")
    print(f"\n📦 Output Summary:")
    print(f"   Location:      {args.out}")
    print(f"   Train samples: {X_train.shape[0]:,}")
    print(f"   Test samples:  {X_test.shape[0]:,}")
    print(f"   Input shape:   {X_train.shape[1]} features")
    print(f"\n💡 Next steps:")
    print(f"   1. Train a model:  python src/train.py --data {args.out}")
    print(f"   2. View help:      python src/train.py --help")
    print(f"{'='*70}\n")

    return 0


if __name__ == '__main__':
    import sys
    sys.exit(main())
