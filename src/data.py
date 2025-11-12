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
        """
        self.fs = fs
        self.tmax = tmax
        self.freqs = np.array([1.0, 3.0, 5.0, 7.0])  # Hz
        self.n_freqs = len(self.freqs)
        self.n_samples = int(fs * tmax)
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
        """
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

        return X, y


def main():
    parser = argparse.ArgumentParser(description='Generate sine wave demixer dataset')
    parser.add_argument('--out', type=str, default='data/', help='Output directory')
    parser.add_argument('--fs', type=int, default=1000, help='Sampling rate (Hz)')
    parser.add_argument('--tmax', type=float, default=10.0, help='Duration (seconds)')
    parser.add_argument('--n-train', type=int, default=40000, help='Training samples (total)')
    parser.add_argument('--n-test', type=int, default=40000, help='Test samples (total)')
    parser.add_argument('--train-seed', type=int, default=1, help='Random seed for training')
    parser.add_argument('--test-seed', type=int, default=2, help='Random seed for test')

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.out, exist_ok=True)

    # Calculate number of signals needed
    # Each signal generates n_samples * n_freqs samples
    n_freqs = 4
    samples_per_signal = int(args.fs * args.tmax) * n_freqs
    n_train_signals = max(1, args.n_train // samples_per_signal)
    n_test_signals = max(1, args.n_test // samples_per_signal)

    print(f"Generating datasets...")
    print(f"  Sampling rate: {args.fs} Hz")
    print(f"  Duration: {args.tmax} s")
    print(f"  Time steps per signal: {int(args.fs * args.tmax)}")
    print(f"  Frequencies: [1, 3, 5, 7] Hz")

    # Generate training data
    print(f"\nGenerating training data (seed={args.train_seed})...")
    train_dataset = SineWaveDataset(fs=args.fs, tmax=args.tmax, seed=args.train_seed)
    X_train, y_train = train_dataset.create_dataset(n_train_signals)
    print(f"  Training set: {X_train.shape[0]} samples, shape {X_train.shape}")

    # Generate test data
    print(f"\nGenerating test data (seed={args.test_seed})...")
    test_dataset = SineWaveDataset(fs=args.fs, tmax=args.tmax, seed=args.test_seed)
    X_test, y_test = test_dataset.create_dataset(n_test_signals)
    print(f"  Test set: {X_test.shape[0]} samples, shape {X_test.shape}")

    # Save datasets
    train_file = os.path.join(args.out, 'train.npz')
    test_file = os.path.join(args.out, 'test.npz')

    np.savez(train_file, X=X_train, y=y_train)
    np.savez(test_file, X=X_test, y=y_test)

    print(f"\nDatasets saved:")
    print(f"  Train: {train_file}")
    print(f"  Test: {test_file}")

    # Save metadata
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
    print(f"  Metadata: {metadata_file}")


if __name__ == '__main__':
    main()
