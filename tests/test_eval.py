"""
Unit tests for eval.py module.

Tests cover:
- Data loading for evaluation
- Prediction generation
- Frequency data extraction
"""

import sys
import os
import tempfile
import shutil

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import torch
import pytest

from eval import load_data, predict, extract_frequency_data
from model import create_model


class TestEvalLoadData:
    """Test suite for eval.py load_data function."""

    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()

    def teardown_method(self):
        """Clean up test fixtures."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_load_data_test_split(self):
        """Test loading test split."""
        X_test = np.random.randn(100, 5).astype(np.float32)
        y_test = np.random.randn(100).astype(np.float32)

        np.savez(os.path.join(self.temp_dir, 'test.npz'), X=X_test, y=y_test)

        X, y, metadata = load_data(self.temp_dir, split='test')

        assert X.shape == torch.Size([100, 5])
        assert y.shape == torch.Size([100])

    def test_load_data_train_split(self):
        """Test loading train split."""
        X_train = np.random.randn(200, 5).astype(np.float32)
        y_train = np.random.randn(200).astype(np.float32)

        np.savez(os.path.join(self.temp_dir, 'train.npz'), X=X_train, y=y_train)

        X, y, metadata = load_data(self.temp_dir, split='train')

        assert X.shape == torch.Size([200, 5])
        assert y.shape == torch.Size([200])

    def test_load_data_with_metadata(self):
        """Test loading data with metadata."""
        X = np.random.randn(50, 5).astype(np.float32)
        y = np.random.randn(50).astype(np.float32)

        np.savez(os.path.join(self.temp_dir, 'test.npz'), X=X, y=y)

        metadata_dict = {'fs': 1000, 'freqs': [1.0, 3.0, 5.0, 7.0]}
        np.savez(os.path.join(self.temp_dir, 'metadata.npz'), **metadata_dict)

        X_loaded, y_loaded, metadata = load_data(self.temp_dir, split='test')

        assert 'fs' in metadata
        assert metadata['fs'] == 1000

    def test_load_data_missing_file(self):
        """Test that missing file raises error."""
        with pytest.raises(FileNotFoundError):
            load_data(self.temp_dir, split='test')


class TestPredict:
    """Test suite for predict function."""

    def test_predict_basic(self):
        """Test basic prediction."""
        model = create_model()
        model.eval()
        device = torch.device('cpu')

        X = torch.randn(64, 5)

        predictions = predict(model, X, device, batch_size=16)

        assert predictions.shape == (64,)
        assert isinstance(predictions, np.ndarray)

    def test_predict_different_batch_sizes(self):
        """Test prediction with different batch sizes."""
        model = create_model()
        model.eval()
        device = torch.device('cpu')

        X = torch.randn(100, 5)

        # Test different batch sizes
        for batch_size in [16, 32, 100]:
            predictions = predict(model, X, device, batch_size=batch_size)
            assert predictions.shape == (100,)

    def test_predict_deterministic(self):
        """Test that predictions are deterministic."""
        model = create_model()
        model.eval()
        device = torch.device('cpu')

        X = torch.randn(32, 5)

        pred1 = predict(model, X, device)
        pred2 = predict(model, X, device)

        np.testing.assert_array_almost_equal(pred1, pred2,
            err_msg="Predictions should be deterministic in eval mode")

    def test_predict_small_dataset(self):
        """Test prediction on small dataset."""
        model = create_model()
        model.eval()
        device = torch.device('cpu')

        X = torch.randn(5, 5)

        predictions = predict(model, X, device, batch_size=2)

        assert predictions.shape == (5,)

    def test_predict_single_sample(self):
        """Test prediction on single sample."""
        model = create_model()
        model.eval()
        device = torch.device('cpu')

        X = torch.randn(1, 5)

        predictions = predict(model, X, device, batch_size=1)

        assert predictions.shape == (1,)


class TestExtractFrequencyData:
    """Test suite for extract_frequency_data function."""

    def test_extract_frequency_data_basic(self):
        """Test basic frequency data extraction."""
        # Create dataset with one-hot encoding
        n_total = 1000
        X = np.random.randn(n_total, 5).astype(np.float32)
        y = np.random.randn(n_total).astype(np.float32)

        # Set one-hot encoding for frequency 0
        X[:, 1:] = 0  # Clear all one-hot
        X[::4, 1] = 1  # Frequency 0 every 4th sample

        X_torch = torch.from_numpy(X)
        y_torch = torch.from_numpy(y)

        S_values, target_values, indices = extract_frequency_data(
            X_torch, y_torch, freq_idx=0, n_samples=100
        )

        assert len(S_values) == 100
        assert len(target_values) == 100
        assert len(indices) == 100

    def test_extract_frequency_data_different_frequencies(self):
        """Test extraction for different frequency indices."""
        n_total = 4000  # Enough for 1000 samples per frequency
        X = np.zeros((n_total, 5), dtype=np.float32)
        y = np.random.randn(n_total).astype(np.float32)

        # Assign one-hot encoding
        for i in range(n_total):
            freq_idx = i % 4
            X[i, 1 + freq_idx] = 1  # Set one-hot

        X_torch = torch.from_numpy(X)
        y_torch = torch.from_numpy(y)

        # Extract each frequency
        for freq_idx in range(4):
            S_values, target_values, indices = extract_frequency_data(
                X_torch, y_torch, freq_idx=freq_idx, n_samples=100
            )

            assert len(S_values) == 100
            assert len(target_values) == 100

            # Verify that all extracted samples have correct one-hot encoding
            for idx in indices:
                assert X_torch[idx, 1 + freq_idx] == 1

    def test_extract_frequency_data_fewer_samples(self):
        """Test extraction when requesting fewer samples than available."""
        n_total = 1000
        X = np.zeros((n_total, 5), dtype=np.float32)
        y = np.random.randn(n_total).astype(np.float32)

        # Set frequency 0 for all samples
        X[:, 1] = 1

        X_torch = torch.from_numpy(X)
        y_torch = torch.from_numpy(y)

        S_values, target_values, indices = extract_frequency_data(
            X_torch, y_torch, freq_idx=0, n_samples=50
        )

        assert len(S_values) == 50
        assert len(target_values) == 50
        assert len(indices) == 50

    def test_extract_frequency_data_returns_correct_values(self):
        """Test that extracted values match original data."""
        n_total = 400
        X = np.zeros((n_total, 5), dtype=np.float32)
        y = np.arange(n_total, dtype=np.float32)  # Use sequential values for easy verification

        # Set frequency 2 for every 4th sample
        for i in range(0, n_total, 4):
            X[i, 3] = 1  # Frequency index 2 → column 3

        X_torch = torch.from_numpy(X)
        y_torch = torch.from_numpy(y)

        S_values, target_values, indices = extract_frequency_data(
            X_torch, y_torch, freq_idx=2, n_samples=50
        )

        # Verify that S_values match X[:, 0] at the extracted indices
        for i, idx in enumerate(indices):
            assert S_values[i] == X[idx, 0]
            assert target_values[i] == y[idx]


class TestEvalIntegration:
    """Integration tests for eval workflow."""

    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()

    def teardown_method(self):
        """Clean up test fixtures."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_full_eval_workflow(self):
        """Test complete evaluation workflow."""
        # Create fake dataset
        n_samples = 1000
        X = np.zeros((n_samples, 5), dtype=np.float32)
        y = np.random.randn(n_samples).astype(np.float32)

        # Create one-hot encoding
        for i in range(n_samples):
            freq_idx = i % 4
            X[i, 1 + freq_idx] = 1

        # Save dataset
        np.savez(os.path.join(self.temp_dir, 'test.npz'), X=X, y=y)

        # Load data
        X_loaded, y_loaded, metadata = load_data(self.temp_dir, split='test')

        # Create model and predict
        model = create_model()
        model.eval()
        device = torch.device('cpu')

        predictions = predict(model, X_loaded, device)

        # Extract frequency data
        S_vals, target_vals, indices = extract_frequency_data(
            X_loaded, y_loaded, freq_idx=0, n_samples=100
        )

        # Verify shapes
        assert len(predictions) == n_samples
        assert len(S_vals) == 100
        assert len(target_vals) == 100


class TestPlottingFunctions:
    """Tests for plotting functions."""

    def test_plot_single_frequency(self, tmp_path):
        """Test single frequency plotting."""
        from eval import plot_single_frequency
        import numpy as np

        # Create test data
        predictions = np.sin(np.linspace(0, 2*np.pi, 100))
        targets = np.sin(np.linspace(0, 2*np.pi, 100))
        S_values = predictions + np.random.randn(100) * 0.1
        freq = 3.0
        fs = 1000

        # Plot to temp file
        save_path = tmp_path / "test_plot.png"
        plot_single_frequency(predictions, targets, S_values, freq, fs, str(save_path))

        # Verify file created
        assert save_path.exists()

    def test_plot_all_frequencies(self, tmp_path):
        """Test all frequencies plotting."""
        from eval import plot_all_frequencies
        import numpy as np

        # Create test data for 4 frequencies
        all_predictions = []
        all_targets = []
        for _ in range(4):
            predictions = np.sin(np.linspace(0, 2*np.pi, 100))
            targets = np.sin(np.linspace(0, 2*np.pi, 100))
            all_predictions.append(predictions)
            all_targets.append(targets)

        freqs = [1.0, 3.0, 5.0, 7.0]
        fs = 1000

        # Plot to temp file
        save_path = tmp_path / "test_all_freqs.png"
        plot_all_frequencies(all_predictions, all_targets, freqs, fs, str(save_path))

        # Verify file created
        assert save_path.exists()


class TestErrorHandling:
    """Tests for error handling in eval."""

    def test_load_data_invalid_split(self):
        """Test loading data with invalid split."""
        from eval import load_data

        with pytest.raises(ValueError, match="split must be"):
            load_data('data/', split='invalid')

    def test_load_data_missing_file(self):
        """Test loading data with missing file."""
        from eval import load_data

        with pytest.raises(FileNotFoundError):
            load_data('nonexistent_dir/', split='test')

    def test_load_data_corrupted_file(self, tmp_path):
        """Test loading corrupted data file."""
        from eval import load_data

        # Create a corrupted file
        bad_file = tmp_path / "test.npz"
        with open(bad_file, 'w') as f:
            f.write("corrupted data")

        with pytest.raises(RuntimeError, match="Failed to load dataset"):
            load_data(str(tmp_path), split='test')
