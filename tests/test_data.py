"""
Comprehensive unit tests for data.py module.

Tests cover:
- Dataset initialization
- Single signal generation
- Full dataset creation
- Edge cases (different parameters)
- Reproducibility with seeds
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import pytest

from data import SineWaveDataset


class TestSineWaveDataset:
    """Test suite for SineWaveDataset class."""

    def test_initialization_default(self):
        """Test dataset initialization with default parameters."""
        dataset = SineWaveDataset()

        assert dataset.fs == 1000, "Default sampling rate should be 1000 Hz"
        assert dataset.tmax == 10.0, "Default duration should be 10.0 seconds"
        assert len(dataset.freqs) == 4, "Should have 4 base frequencies"
        assert np.array_equal(dataset.freqs, [1.0, 3.0, 5.0, 7.0]), \
            "Default frequencies should be [1.0, 3.0, 5.0, 7.0]"
        assert dataset.t.shape[0] == 10000, "Should have 10000 time samples"

    def test_initialization_custom(self):
        """Test dataset initialization with custom parameters."""
        custom_fs = 500
        custom_tmax = 5.0
        dataset = SineWaveDataset(fs=custom_fs, tmax=custom_tmax, seed=123)

        assert dataset.fs == custom_fs
        assert dataset.tmax == custom_tmax
        assert dataset.t.shape[0] == int(custom_fs * custom_tmax)

    def test_single_signal_shapes(self):
        """Test that single signal generation produces correct shapes."""
        dataset = SineWaveDataset(seed=42)
        S, targets = dataset.generate_single_signal()

        n_samples = 10000
        assert S.shape == (n_samples,), f"Expected S.shape=({n_samples},)"
        assert targets.shape == (4, n_samples), f"Expected targets.shape=(4, {n_samples})"

    def test_single_signal_values(self):
        """Test that single signal values are within expected ranges."""
        dataset = SineWaveDataset(seed=42)
        S, targets = dataset.generate_single_signal()

        # Mixed signal should be bounded (sum of sines with amplitude ~1)
        assert np.abs(S).max() < 2.0, "Mixed signal amplitude too large"

        # Each target should be a sine wave (bounded by -1 to 1)
        for i in range(4):
            assert np.abs(targets[i]).max() <= 1.0, \
                f"Target {i} amplitude should be ≤ 1.0"

    def test_reproducibility_with_seed(self):
        """Test that same seed produces same signals."""
        seed = 999

        dataset1 = SineWaveDataset(seed=seed)
        S1, targets1 = dataset1.generate_single_signal()

        dataset2 = SineWaveDataset(seed=seed)
        S2, targets2 = dataset2.generate_single_signal()

        np.testing.assert_array_almost_equal(S1, S2, decimal=10,
            err_msg="Same seed should produce identical signals")
        np.testing.assert_array_almost_equal(targets1, targets2, decimal=10,
            err_msg="Same seed should produce identical targets")

    def test_different_seeds_produce_different_signals(self):
        """Test that different seeds produce different signals."""
        dataset1 = SineWaveDataset(seed=1)
        S1, _ = dataset1.generate_single_signal()

        dataset2 = SineWaveDataset(seed=2)
        S2, _ = dataset2.generate_single_signal()

        # Signals should be different
        assert not np.allclose(S1, S2), \
            "Different seeds should produce different signals"

    def test_create_dataset_shapes(self):
        """Test that dataset creation produces correct shapes."""
        dataset = SineWaveDataset(seed=42)
        n_signals = 5
        X, y = dataset.create_dataset(n_signals)

        n_samples = 10000
        expected_samples = n_signals * n_samples * 4  # 4 frequencies

        assert X.shape == (expected_samples, 5), \
            f"Expected X.shape=({expected_samples}, 5)"
        assert y.shape == (expected_samples,), \
            f"Expected y.shape=({expected_samples},)"

    def test_create_dataset_onehot_encoding(self):
        """Test that one-hot encoding is correct."""
        dataset = SineWaveDataset(seed=42)
        X, y = dataset.create_dataset(2)

        # Extract one-hot vectors
        onehot = X[:, 1:]

        # Should have exactly 4 unique one-hot vectors
        unique_onehots = np.unique(onehot, axis=0)
        assert unique_onehots.shape[0] == 4, \
            "Should have 4 unique one-hot vectors"

        # Each row should sum to 1 (one-hot property)
        row_sums = np.sum(onehot, axis=1)
        np.testing.assert_array_almost_equal(row_sums, np.ones(X.shape[0]),
            err_msg="Each one-hot vector should sum to 1")

        # Each one-hot vector should be all zeros except one 1
        for row in unique_onehots:
            assert np.sum(row == 1) == 1, "Each vector should have exactly one 1"
            assert np.sum(row == 0) == 3, "Each vector should have exactly three 0s"

    def test_create_dataset_signal_column(self):
        """Test that first column contains mixed signal values."""
        dataset = SineWaveDataset(seed=42)
        X, y = dataset.create_dataset(2)

        # First column should be the mixed signal S[t]
        S_column = X[:, 0]

        # Should have reasonable values
        assert np.abs(S_column).max() < 2.0, \
            "Mixed signal values should be bounded"

    def test_create_dataset_target_values(self):
        """Test that target values are sine waves."""
        dataset = SineWaveDataset(seed=42)
        X, y = dataset.create_dataset(2)

        # Targets should be bounded sine waves
        assert np.abs(y).max() <= 1.0, \
            "Target values should be bounded by ±1"

    def test_create_dataset_reproducibility(self):
        """Test that dataset creation is reproducible with same seed."""
        seed = 777
        n_signals = 3

        dataset1 = SineWaveDataset(seed=seed)
        X1, y1 = dataset1.create_dataset(n_signals)

        dataset2 = SineWaveDataset(seed=seed)
        X2, y2 = dataset2.create_dataset(n_signals)

        np.testing.assert_array_almost_equal(X1, X2, decimal=10,
            err_msg="Same seed should produce identical X")
        np.testing.assert_array_almost_equal(y1, y2, decimal=10,
            err_msg="Same seed should produce identical y")

    def test_large_dataset(self):
        """Test that large dataset can be created."""
        dataset = SineWaveDataset(seed=42)
        n_signals = 100
        X, y = dataset.create_dataset(n_signals)

        expected_samples = n_signals * 10000 * 4
        assert X.shape[0] == expected_samples, \
            f"Large dataset should have {expected_samples} samples"

    def test_signal_frequencies_present(self):
        """Test that all target frequencies are present in dataset."""
        dataset = SineWaveDataset(seed=42)
        n_signals = 10
        X, y = dataset.create_dataset(n_signals)

        # Extract one-hot vectors
        onehot = X[:, 1:]

        # Count how many samples for each frequency
        for i in range(4):
            freq_mask = onehot[:, i] == 1
            freq_count = np.sum(freq_mask)
            expected_count = n_signals * 10000
            assert freq_count == expected_count, \
                f"Frequency {i} should have {expected_count} samples"

    def test_time_vector(self):
        """Test that time vector is correctly generated."""
        dataset = SineWaveDataset(fs=1000, tmax=10.0)

        assert len(dataset.t) == 10000
        assert dataset.t[0] == 0.0
        assert np.isclose(dataset.t[-1], 9.999), \
            "Last time point should be close to tmax"

        # Check uniform spacing
        dt = 1.0 / 1000
        expected_t = np.arange(0, 10.0, dt)
        np.testing.assert_array_almost_equal(dataset.t, expected_t)

    def test_edge_case_single_signal_dataset(self):
        """Test creating dataset with just one signal."""
        dataset = SineWaveDataset(seed=42)
        X, y = dataset.create_dataset(n_signals=1)

        expected_samples = 1 * 10000 * 4
        assert X.shape[0] == expected_samples

    def test_noise_variation(self):
        """Test that noise parameters vary across signals."""
        dataset = SineWaveDataset(seed=42)

        # Generate multiple signals
        signals = []
        for _ in range(5):
            S, _ = dataset.generate_single_signal()
            signals.append(S)

        # Signals should differ due to random noise
        for i in range(len(signals) - 1):
            assert not np.allclose(signals[i], signals[i+1]), \
                "Sequential signals should differ due to noise"
