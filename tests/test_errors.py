"""
Tests for error handling and edge cases.

This module tests that the system handles errors gracefully and provides
clear error messages for various failure scenarios.
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import tempfile
import shutil
import pytest
import numpy as np
import torch

from data import SineWaveDataset
from model import SineDemixerLSTM
from utils import AverageMeter, save_checkpoint, load_checkpoint
from train import load_data as train_load_data
from eval import load_data as eval_load_data


class TestDataErrors:
    """Test error handling in data generation."""

    def test_invalid_fs_negative(self):
        """Test that negative sampling rate raises ValueError."""
        with pytest.raises(ValueError, match="Sampling rate must be positive"):
            SineWaveDataset(fs=-100)

    def test_invalid_fs_zero(self):
        """Test that zero sampling rate raises ValueError."""
        with pytest.raises(ValueError, match="Sampling rate must be positive"):
            SineWaveDataset(fs=0)

    def test_invalid_fs_too_low(self):
        """Test that very low sampling rate raises ValueError."""
        with pytest.raises(ValueError, match="Sampling rate too low"):
            SineWaveDataset(fs=5)

    def test_invalid_fs_type(self):
        """Test that non-numeric fs raises TypeError."""
        with pytest.raises(TypeError, match="Sampling rate must be numeric"):
            SineWaveDataset(fs="100")

    def test_invalid_tmax_negative(self):
        """Test that negative duration raises ValueError."""
        with pytest.raises(ValueError, match="Duration must be positive"):
            SineWaveDataset(tmax=-10)

    def test_invalid_tmax_zero(self):
        """Test that zero duration raises ValueError."""
        with pytest.raises(ValueError, match="Duration must be positive"):
            SineWaveDataset(tmax=0)

    def test_invalid_tmax_too_large(self):
        """Test that very large duration raises ValueError."""
        with pytest.raises(ValueError, match="Duration too large"):
            SineWaveDataset(tmax=2000)

    def test_invalid_tmax_type(self):
        """Test that non-numeric tmax raises TypeError."""
        with pytest.raises(TypeError, match="Duration must be numeric"):
            SineWaveDataset(tmax="10")

    def test_invalid_seed_type(self):
        """Test that non-integer seed raises TypeError."""
        with pytest.raises(TypeError, match="Seed must be an integer"):
            SineWaveDataset(seed=42.5)

    def test_invalid_n_signals_negative(self):
        """Test that negative n_signals raises ValueError."""
        dataset = SineWaveDataset()
        with pytest.raises(ValueError, match="n_signals must be positive"):
            dataset.create_dataset(-10)

    def test_invalid_n_signals_zero(self):
        """Test that zero n_signals raises ValueError."""
        dataset = SineWaveDataset()
        with pytest.raises(ValueError, match="n_signals must be positive"):
            dataset.create_dataset(0)

    def test_invalid_n_signals_type(self):
        """Test that non-integer n_signals raises TypeError."""
        dataset = SineWaveDataset()
        with pytest.raises(TypeError, match="n_signals must be an integer"):
            dataset.create_dataset(10.5)

    def test_too_many_signals(self):
        """Test that very large n_signals raises ValueError."""
        dataset = SineWaveDataset()
        with pytest.raises(ValueError, match="n_signals too large"):
            dataset.create_dataset(2000000)


class TestModelErrors:
    """Test error handling in model."""

    def test_invalid_input_dim_negative(self):
        """Test that negative input_dim raises ValueError."""
        with pytest.raises(ValueError, match="input_dim must be positive"):
            SineDemixerLSTM(input_dim=-5)

    def test_invalid_input_dim_zero(self):
        """Test that zero input_dim raises ValueError."""
        with pytest.raises(ValueError, match="input_dim must be positive"):
            SineDemixerLSTM(input_dim=0)

    def test_invalid_input_dim_type(self):
        """Test that non-integer input_dim raises TypeError."""
        with pytest.raises(TypeError, match="input_dim must be an integer"):
            SineDemixerLSTM(input_dim=5.5)

    def test_invalid_hidden_size_negative(self):
        """Test that negative hidden_size raises ValueError."""
        with pytest.raises(ValueError, match="hidden_size must be positive"):
            SineDemixerLSTM(hidden_size=-32)

    def test_invalid_hidden_size_zero(self):
        """Test that zero hidden_size raises ValueError."""
        with pytest.raises(ValueError, match="hidden_size must be positive"):
            SineDemixerLSTM(hidden_size=0)

    def test_invalid_hidden_size_type(self):
        """Test that non-integer hidden_size raises TypeError."""
        with pytest.raises(TypeError, match="hidden_size must be an integer"):
            SineDemixerLSTM(hidden_size="32")

    def test_invalid_num_layers_negative(self):
        """Test that negative num_layers raises ValueError."""
        with pytest.raises(ValueError, match="num_layers must be positive"):
            SineDemixerLSTM(num_layers=-1)

    def test_invalid_num_layers_zero(self):
        """Test that zero num_layers raises ValueError."""
        with pytest.raises(ValueError, match="num_layers must be positive"):
            SineDemixerLSTM(num_layers=0)

    def test_invalid_output_dim_negative(self):
        """Test that negative output_dim raises ValueError."""
        with pytest.raises(ValueError, match="output_dim must be positive"):
            SineDemixerLSTM(output_dim=-1)

    def test_wrong_input_dimensions(self):
        """Test that wrong tensor dimensions raise ValueError."""
        model = SineDemixerLSTM()
        x = torch.randn(16, 5)  # 2D instead of 3D

        with pytest.raises(ValueError, match="Input must be 3D"):
            model(x)

    def test_input_dimension_mismatch(self):
        """Test that input dimension mismatch raises ValueError."""
        model = SineDemixerLSTM(input_dim=5)
        x = torch.randn(16, 1, 10)  # Wrong input_dim

        with pytest.raises(ValueError, match="Input dimension mismatch"):
            model(x)

    def test_input_contains_nan(self):
        """Test that NaN in input raises ValueError."""
        model = SineDemixerLSTM()
        x = torch.randn(16, 1, 5)
        x[0, 0, 0] = float('nan')

        with pytest.raises(ValueError, match="Input contains NaN"):
            model(x)

    def test_input_contains_inf(self):
        """Test that inf in input raises ValueError."""
        model = SineDemixerLSTM()
        x = torch.randn(16, 1, 5)
        x[0, 0, 0] = float('inf')

        with pytest.raises(ValueError, match="Input contains infinite"):
            model(x)

    def test_non_tensor_input(self):
        """Test that non-tensor input raises TypeError."""
        model = SineDemixerLSTM()

        with pytest.raises(TypeError, match="Input must be a torch.Tensor"):
            model([1, 2, 3])


class TestCheckpointErrors:
    """Test error handling in checkpoint loading/saving."""

    def test_load_nonexistent_checkpoint(self):
        """Test that loading non-existent checkpoint raises FileNotFoundError."""
        model = SineDemixerLSTM()

        with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
            load_checkpoint(model, None, 'nonexistent.pt')

    def test_load_corrupted_checkpoint(self):
        """Test that loading corrupted checkpoint raises RuntimeError."""
        model = SineDemixerLSTM()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.pt', delete=False) as f:
            f.write("corrupted data")
            temp_path = f.name

        try:
            with pytest.raises(RuntimeError, match="Failed to load checkpoint"):
                load_checkpoint(model, None, temp_path)
        finally:
            os.unlink(temp_path)

    def test_load_checkpoint_wrong_format(self):
        """Test that checkpoint with wrong format raises RuntimeError."""
        model = SineDemixerLSTM()

        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            torch.save("not a dict", f.name)
            temp_path = f.name

        try:
            with pytest.raises(RuntimeError, match="Invalid checkpoint format"):
                load_checkpoint(model, None, temp_path)
        finally:
            os.unlink(temp_path)

    def test_load_checkpoint_missing_key(self):
        """Test that checkpoint missing model_state_dict raises RuntimeError."""
        model = SineDemixerLSTM()

        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            torch.save({'epoch': 1}, f.name)
            temp_path = f.name

        try:
            with pytest.raises(RuntimeError, match="missing 'model_state_dict'"):
                load_checkpoint(model, None, temp_path)
        finally:
            os.unlink(temp_path)

    def test_load_checkpoint_architecture_mismatch(self):
        """Test that loading checkpoint with wrong architecture raises RuntimeError."""
        model1 = SineDemixerLSTM(hidden_size=32)
        model2 = SineDemixerLSTM(hidden_size=64)

        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            checkpoint = {
                'epoch': 1,
                'model_state_dict': model1.state_dict(),
                'loss': 0.1
            }
            torch.save(checkpoint, f.name)
            temp_path = f.name

        try:
            with pytest.raises(RuntimeError, match="Failed to load model state"):
                load_checkpoint(model2, None, temp_path)
        finally:
            os.unlink(temp_path)

    def test_save_checkpoint_permission_denied(self):
        """Test that saving to read-only directory raises error."""
        model = SineDemixerLSTM()
        optimizer = torch.optim.Adam(model.parameters())

        # Create a read-only directory
        with tempfile.TemporaryDirectory() as tmpdir:
            readonly_dir = os.path.join(tmpdir, 'readonly')
            os.makedirs(readonly_dir)
            os.chmod(readonly_dir, 0o444)

            try:
                # PyTorch wraps permission errors in RuntimeError
                with pytest.raises((PermissionError, RuntimeError, OSError)):
                    save_checkpoint(model, optimizer, 1, 0.1,
                                  os.path.join(readonly_dir, 'test.pt'))
            finally:
                # Restore permissions for cleanup
                os.chmod(readonly_dir, 0o755)


class TestDataLoadingErrors:
    """Test error handling in data loading."""

    def test_load_nonexistent_data(self):
        """Test that loading non-existent data raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="Dataset files not found"):
            train_load_data('nonexistent_dir/')

    def test_load_corrupted_data_file(self):
        """Test that loading corrupted data file raises RuntimeError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create corrupted file
            train_file = os.path.join(tmpdir, 'train.npz')
            test_file = os.path.join(tmpdir, 'test.npz')

            with open(train_file, 'w') as f:
                f.write("corrupted")
            with open(test_file, 'w') as f:
                f.write("corrupted")

            with pytest.raises(RuntimeError, match="Failed to load dataset"):
                train_load_data(tmpdir)

    def test_load_data_missing_keys(self):
        """Test that data missing required keys raises RuntimeError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            train_file = os.path.join(tmpdir, 'train.npz')
            test_file = os.path.join(tmpdir, 'test.npz')

            # Save with wrong keys
            np.savez(train_file, wrong_key=np.zeros((10, 5)))
            np.savez(test_file, X=np.zeros((10, 5)), y=np.zeros(10))

            with pytest.raises(RuntimeError, match="missing 'X' or 'y'"):
                train_load_data(tmpdir)

    def test_load_data_shape_mismatch(self):
        """Test that mismatched shapes raise ValueError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            train_file = os.path.join(tmpdir, 'train.npz')
            test_file = os.path.join(tmpdir, 'test.npz')

            # Mismatched shapes
            np.savez(train_file, X=np.zeros((100, 5)), y=np.zeros(50))
            np.savez(test_file, X=np.zeros((10, 5)), y=np.zeros(10))

            with pytest.raises(ValueError, match="data size mismatch"):
                train_load_data(tmpdir)

    def test_load_empty_dataset(self):
        """Test that empty dataset raises ValueError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            train_file = os.path.join(tmpdir, 'train.npz')
            test_file = os.path.join(tmpdir, 'test.npz')

            # Empty datasets
            np.savez(train_file, X=np.zeros((0, 5)), y=np.zeros(0))
            np.savez(test_file, X=np.zeros((0, 5)), y=np.zeros(0))

            with pytest.raises(ValueError, match="Dataset is empty"):
                train_load_data(tmpdir)

    def test_eval_load_invalid_split(self):
        """Test that invalid split parameter raises ValueError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(ValueError, match="split must be 'train' or 'test'"):
                eval_load_data(tmpdir, split='validation')


class TestAverageMeterErrors:
    """Test error handling in AverageMeter."""

    def test_update_with_non_numeric_value(self):
        """Test that non-numeric value raises TypeError."""
        meter = AverageMeter()

        with pytest.raises(TypeError, match="val must be numeric"):
            meter.update("0.5")

    def test_update_with_non_integer_n(self):
        """Test that non-integer n raises TypeError."""
        meter = AverageMeter()

        with pytest.raises(TypeError, match="n must be an integer"):
            meter.update(0.5, n="1")

    def test_update_with_negative_n(self):
        """Test that negative n raises ValueError."""
        meter = AverageMeter()

        with pytest.raises(ValueError, match="n must be positive"):
            meter.update(0.5, n=-1)

    def test_update_with_zero_n(self):
        """Test that zero n raises ValueError."""
        meter = AverageMeter()

        with pytest.raises(ValueError, match="n must be positive"):
            meter.update(0.5, n=0)

    def test_update_with_nan(self):
        """Test that NaN value raises ValueError."""
        meter = AverageMeter()

        with pytest.raises(ValueError, match="val is NaN"):
            meter.update(float('nan'))

    def test_update_with_inf(self):
        """Test that infinite value raises ValueError."""
        meter = AverageMeter()

        with pytest.raises(ValueError, match="val is infinite"):
            meter.update(float('inf'))


class TestEdgeCases:
    """Test edge cases that should work correctly."""

    def test_very_small_dataset(self):
        """Test that very small but valid dataset works."""
        dataset = SineWaveDataset(fs=100, tmax=0.1)
        X, y = dataset.create_dataset(1)
        assert X.shape[0] > 0
        assert y.shape[0] > 0

    def test_model_with_different_configurations(self):
        """Test model with various valid configurations."""
        # Different input dimensions
        model = SineDemixerLSTM(input_dim=10)
        assert model.input_dim == 10

        # Different hidden sizes
        model = SineDemixerLSTM(hidden_size=64)
        assert model.hidden_size == 64

        # Multiple layers
        model = SineDemixerLSTM(num_layers=2)
        assert model.num_layers == 2

    def test_checkpoint_save_and_load_success(self):
        """Test successful checkpoint save and load."""
        model = SineDemixerLSTM()
        optimizer = torch.optim.Adam(model.parameters())

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, 'test.pt')

            # Save
            save_checkpoint(model, optimizer, 1, 0.1, ckpt_path)
            assert os.path.exists(ckpt_path)

            # Load
            new_model = SineDemixerLSTM()
            new_optimizer = torch.optim.Adam(new_model.parameters())
            epoch, loss = load_checkpoint(new_model, new_optimizer, ckpt_path)

            assert epoch == 1
            assert abs(loss - 0.1) < 1e-6

    def test_average_meter_normal_usage(self):
        """Test AverageMeter with normal valid values."""
        meter = AverageMeter()

        meter.update(0.5)
        assert meter.avg == 0.5

        meter.update(1.0)
        assert abs(meter.avg - 0.75) < 1e-6

        meter.update(0.5, n=2)
        assert abs(meter.avg - 0.625) < 1e-6


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
