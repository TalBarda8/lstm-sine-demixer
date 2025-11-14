"""
Comprehensive unit tests for utils.py module.

Tests cover:
- Seed setting and reproducibility
- Checkpoint saving and loading
- AverageMeter class
- MSE computation
- Device selection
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

from utils import (
    set_seed,
    save_checkpoint,
    load_checkpoint,
    AverageMeter,
    compute_mse,
    get_device
)
from model import create_model


class TestSetSeed:
    """Test suite for set_seed function."""

    def test_set_seed_numpy_reproducibility(self):
        """Test that set_seed makes NumPy operations reproducible."""
        set_seed(42)
        arr1 = np.random.randn(100)

        set_seed(42)
        arr2 = np.random.randn(100)

        np.testing.assert_array_equal(arr1, arr2,
            err_msg="Same seed should produce identical NumPy arrays")

    def test_set_seed_torch_reproducibility(self):
        """Test that set_seed makes PyTorch operations reproducible."""
        set_seed(42)
        tensor1 = torch.randn(100)

        set_seed(42)
        tensor2 = torch.randn(100)

        torch.testing.assert_close(tensor1, tensor2,
            msg="Same seed should produce identical PyTorch tensors")

    def test_set_seed_different_seeds(self):
        """Test that different seeds produce different results."""
        set_seed(1)
        arr1 = np.random.randn(100)

        set_seed(2)
        arr2 = np.random.randn(100)

        assert not np.allclose(arr1, arr2), \
            "Different seeds should produce different results"

    def test_set_seed_with_zero(self):
        """Test that seed=0 works correctly."""
        set_seed(0)
        arr = np.random.randn(10)
        assert arr is not None

    def test_set_seed_with_large_value(self):
        """Test that large seed values work."""
        set_seed(999999)
        arr = np.random.randn(10)
        assert arr is not None


class TestCheckpoints:
    """Test suite for checkpoint saving and loading."""

    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.checkpoint_path = os.path.join(self.temp_dir, 'test_checkpoint.pt')

    def teardown_method(self):
        """Clean up test fixtures."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_save_checkpoint_creates_file(self):
        """Test that save_checkpoint creates a file."""
        model = create_model()
        optimizer = torch.optim.Adam(model.parameters())

        save_checkpoint(model, optimizer, epoch=5, loss=0.123, path=self.checkpoint_path)

        assert os.path.exists(self.checkpoint_path), \
            "Checkpoint file should be created"

    def test_save_checkpoint_creates_directory(self):
        """Test that save_checkpoint creates parent directories."""
        nested_path = os.path.join(self.temp_dir, 'nested', 'dir', 'checkpoint.pt')

        model = create_model()
        optimizer = torch.optim.Adam(model.parameters())

        save_checkpoint(model, optimizer, epoch=1, loss=0.5, path=nested_path)

        assert os.path.exists(nested_path), \
            "Checkpoint should create nested directories"

    def test_save_and_load_checkpoint(self):
        """Test that checkpoint can be saved and loaded."""
        # Create and save checkpoint
        model = create_model()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        save_epoch = 10
        save_loss = 0.456

        save_checkpoint(model, optimizer, epoch=save_epoch, loss=save_loss,
                       path=self.checkpoint_path)

        # Load checkpoint into new model
        new_model = create_model()
        new_optimizer = torch.optim.Adam(new_model.parameters())

        loaded_epoch, loaded_loss = load_checkpoint(new_model, new_optimizer,
                                                     path=self.checkpoint_path)

        assert loaded_epoch == save_epoch, "Loaded epoch should match saved epoch"
        assert np.isclose(loaded_loss, save_loss), "Loaded loss should match saved loss"

    def test_load_checkpoint_model_weights(self):
        """Test that model weights are correctly loaded."""
        # Train model slightly to change weights
        model = create_model()
        optimizer = torch.optim.Adam(model.parameters())

        x = torch.randn(4, 1, 5)
        y = torch.randn(4, 1, 1)

        output, _ = model(x, hidden=None)
        loss = torch.nn.functional.mse_loss(output, y)
        loss.backward()
        optimizer.step()

        # Save checkpoint
        save_checkpoint(model, optimizer, epoch=1, loss=loss.item(),
                       path=self.checkpoint_path)

        # Create new model and load weights
        new_model = create_model()
        new_optimizer = torch.optim.Adam(new_model.parameters())

        load_checkpoint(new_model, new_optimizer, path=self.checkpoint_path)

        # Check that weights match
        for p1, p2 in zip(model.parameters(), new_model.parameters()):
            torch.testing.assert_close(p1, p2,
                msg="Loaded weights should match saved weights")

    def test_load_checkpoint_optimizer_state(self):
        """Test that optimizer state is correctly loaded."""
        model = create_model()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        # Perform one optimization step
        x = torch.randn(4, 1, 5)
        y = torch.randn(4, 1, 1)
        optimizer.zero_grad()
        output, _ = model(x, hidden=None)
        loss = torch.nn.functional.mse_loss(output, y)
        loss.backward()
        optimizer.step()

        # Save checkpoint
        save_checkpoint(model, optimizer, epoch=1, loss=loss.item(),
                       path=self.checkpoint_path)

        # Load into new optimizer
        new_model = create_model()
        new_optimizer = torch.optim.Adam(new_model.parameters())

        load_checkpoint(new_model, new_optimizer, path=self.checkpoint_path)

        # Optimizer state should be loaded (check state_dict keys exist)
        assert len(new_optimizer.state_dict()['state']) > 0, \
            "Optimizer state should be loaded"

    def test_load_checkpoint_without_optimizer(self):
        """Test loading checkpoint with optimizer=None."""
        model = create_model()
        optimizer = torch.optim.Adam(model.parameters())

        save_checkpoint(model, optimizer, epoch=5, loss=0.1,
                       path=self.checkpoint_path)

        new_model = create_model()
        loaded_epoch, loaded_loss = load_checkpoint(new_model, None,
                                                     path=self.checkpoint_path)

        assert loaded_epoch == 5
        assert np.isclose(loaded_loss, 0.1)

    def test_load_checkpoint_file_not_found(self):
        """Test that loading non-existent checkpoint raises error."""
        model = create_model()
        optimizer = torch.optim.Adam(model.parameters())

        with pytest.raises(FileNotFoundError):
            load_checkpoint(model, optimizer, path='nonexistent.pt')


class TestAverageMeter:
    """Test suite for AverageMeter class."""

    def test_initialization(self):
        """Test AverageMeter initialization."""
        meter = AverageMeter()

        assert meter.val == 0
        assert meter.avg == 0
        assert meter.sum == 0
        assert meter.count == 0

    def test_single_update(self):
        """Test single value update."""
        meter = AverageMeter()
        meter.update(5.0)

        assert meter.val == 5.0
        assert meter.avg == 5.0
        assert meter.sum == 5.0
        assert meter.count == 1

    def test_multiple_updates(self):
        """Test multiple value updates."""
        meter = AverageMeter()

        meter.update(10.0)
        meter.update(20.0)
        meter.update(30.0)

        assert meter.val == 30.0  # Last value
        assert meter.avg == 20.0  # Average of 10, 20, 30
        assert meter.sum == 60.0
        assert meter.count == 3

    def test_update_with_count(self):
        """Test update with custom count."""
        meter = AverageMeter()

        meter.update(10.0, n=5)  # Add value 10.0 with count 5

        assert meter.val == 10.0
        assert meter.avg == 10.0
        assert meter.sum == 50.0
        assert meter.count == 5

    def test_update_with_varying_counts(self):
        """Test updates with varying counts."""
        meter = AverageMeter()

        meter.update(10.0, n=2)  # sum=20, count=2
        meter.update(20.0, n=3)  # sum=20+60=80, count=2+3=5

        assert meter.avg == 16.0  # 80 / 5
        assert meter.sum == 80.0
        assert meter.count == 5

    def test_reset(self):
        """Test reset functionality."""
        meter = AverageMeter()

        meter.update(10.0)
        meter.update(20.0)
        meter.reset()

        assert meter.val == 0
        assert meter.avg == 0
        assert meter.sum == 0
        assert meter.count == 0

    def test_reset_and_reuse(self):
        """Test that meter can be reused after reset."""
        meter = AverageMeter()

        meter.update(10.0)
        meter.reset()
        meter.update(5.0)

        assert meter.avg == 5.0
        assert meter.count == 1

    def test_negative_values(self):
        """Test that negative values work correctly."""
        meter = AverageMeter()

        meter.update(-5.0)
        meter.update(-10.0)

        assert meter.avg == -7.5
        assert meter.sum == -15.0

    def test_zero_values(self):
        """Test that zero values work correctly."""
        meter = AverageMeter()

        meter.update(0.0)
        meter.update(0.0)

        assert meter.avg == 0.0

    def test_floating_point_precision(self):
        """Test floating point precision."""
        meter = AverageMeter()

        meter.update(0.1)
        meter.update(0.2)
        meter.update(0.3)

        assert np.isclose(meter.avg, 0.2), \
            "Average should be close to 0.2"


class TestComputeMSE:
    """Test suite for compute_mse function."""

    def test_compute_mse_perfect_match(self):
        """Test MSE with perfect predictions."""
        predictions = np.array([1.0, 2.0, 3.0, 4.0])
        targets = np.array([1.0, 2.0, 3.0, 4.0])

        mse = compute_mse(predictions, targets)

        assert mse == 0.0, "MSE should be 0 for perfect predictions"

    def test_compute_mse_simple_case(self):
        """Test MSE with known values."""
        predictions = np.array([1.0, 2.0, 3.0])
        targets = np.array([1.5, 2.5, 3.5])

        # Expected MSE: mean((0.5, 0.5, 0.5)^2) = mean(0.25, 0.25, 0.25) = 0.25
        mse = compute_mse(predictions, targets)

        assert np.isclose(mse, 0.25), "MSE should be 0.25"

    def test_compute_mse_negative_values(self):
        """Test MSE with negative values."""
        predictions = np.array([-1.0, -2.0, -3.0])
        targets = np.array([1.0, 2.0, 3.0])

        # Expected MSE: mean((4, 16, 36)) = 56/3 ≈ 18.667
        mse = compute_mse(predictions, targets)

        assert np.isclose(mse, 56/3), "MSE should handle negative values"

    def test_compute_mse_zeros(self):
        """Test MSE with zero predictions and targets."""
        predictions = np.zeros(10)
        targets = np.zeros(10)

        mse = compute_mse(predictions, targets)

        assert mse == 0.0

    def test_compute_mse_large_errors(self):
        """Test MSE with large errors."""
        predictions = np.array([0.0, 0.0, 0.0])
        targets = np.array([10.0, 10.0, 10.0])

        mse = compute_mse(predictions, targets)

        assert mse == 100.0, "MSE should be 100.0"

    def test_compute_mse_multidimensional(self):
        """Test MSE with multidimensional arrays."""
        predictions = np.array([[1, 2], [3, 4]])
        targets = np.array([[1, 3], [3, 5]])

        # Errors: [0, 1, 0, 1]^2 = [0, 1, 0, 1], mean = 0.5
        mse = compute_mse(predictions, targets)

        assert np.isclose(mse, 0.5)

    def test_compute_mse_single_value(self):
        """Test MSE with single value."""
        predictions = np.array([5.0])
        targets = np.array([3.0])

        mse = compute_mse(predictions, targets)

        assert mse == 4.0  # (5-3)^2 = 4


class TestGetDevice:
    """Test suite for get_device function."""

    def test_get_device_returns_device(self):
        """Test that get_device returns a torch.device."""
        device = get_device()

        assert isinstance(device, torch.device)

    def test_get_device_type(self):
        """Test that device type is cuda, mps, or cpu."""
        device = get_device()

        assert device.type in ['cuda', 'mps', 'cpu'], \
            "Device type should be 'cuda', 'mps', or 'cpu'"

    def test_get_device_consistency(self):
        """Test that get_device returns consistent device."""
        device1 = get_device()
        device2 = get_device()

        assert device1.type == device2.type, \
            "Multiple calls should return same device type"

    def test_get_device_cpu_forced(self):
        """Test forcing CPU device."""
        device = get_device('cpu')
        assert device.type == 'cpu'

    def test_get_device_auto(self):
        """Test auto device selection."""
        device = get_device('auto')
        assert device.type in ['cuda', 'mps', 'cpu']

    def test_get_device_yes_option(self):
        """Test 'yes' option (backward compatibility)."""
        device = get_device('yes')
        assert device.type in ['cuda', 'mps', 'cpu']

    def test_get_device_no_option(self):
        """Test 'no' option (backward compatibility)."""
        device = get_device('no')
        assert device.type == 'cpu'

    def test_get_device_invalid_option(self):
        """Test invalid device option raises ValueError."""
        with pytest.raises(ValueError, match="Invalid use_gpu option"):
            get_device('invalid_option')


class TestPerformanceProfiler:
    """Tests for PerformanceProfiler class."""

    def test_profiler_initialization(self):
        """Test PerformanceProfiler initialization."""
        from utils import PerformanceProfiler

        device = torch.device('cpu')
        profiler = PerformanceProfiler(device)

        assert profiler.device == device
        assert profiler.metrics['device'] == 'cpu'
        assert profiler.metrics['epochs'] == []
        assert profiler.metrics['total_time'] == 0.0

    def test_profiler_epoch_tracking(self):
        """Test epoch timing and metrics tracking."""
        from utils import PerformanceProfiler
        import time

        device = torch.device('cpu')
        profiler = PerformanceProfiler(device)

        # Simulate an epoch
        profiler.start_epoch()
        time.sleep(0.01)  # Small delay
        profiler.end_epoch(1, 0.5, 0.6)

        assert len(profiler.metrics['epochs']) == 1
        assert profiler.metrics['epochs'][0]['epoch'] == 1
        assert profiler.metrics['epochs'][0]['train_loss'] == 0.5
        assert profiler.metrics['epochs'][0]['test_loss'] == 0.6
        assert profiler.metrics['epochs'][0]['time_seconds'] > 0

    def test_profiler_multiple_epochs(self):
        """Test tracking multiple epochs."""
        from utils import PerformanceProfiler
        import time

        device = torch.device('cpu')
        profiler = PerformanceProfiler(device)

        # Track 3 epochs
        for i in range(1, 4):
            profiler.start_epoch()
            time.sleep(0.01)
            profiler.end_epoch(i, 0.5 - i*0.1, 0.6 - i*0.1)

        assert len(profiler.metrics['epochs']) == 3
        assert profiler.metrics['epochs'][2]['epoch'] == 3

    def test_profiler_finalize(self):
        """Test profiler finalization computes aggregates."""
        from utils import PerformanceProfiler
        import time

        device = torch.device('cpu')
        profiler = PerformanceProfiler(device)

        # Track epochs
        for i in range(1, 3):
            profiler.start_epoch()
            time.sleep(0.01)
            profiler.end_epoch(i, 0.5, 0.6)

        # Finalize with 1000 samples
        profiler.finalize(1000)

        assert profiler.metrics['total_time'] > 0
        assert profiler.metrics['avg_epoch_time'] > 0
        assert profiler.metrics['training_samples_per_sec'] > 0

    def test_profiler_save_report(self, tmp_path):
        """Test saving performance report to JSON."""
        from utils import PerformanceProfiler
        import json

        device = torch.device('cpu')
        profiler = PerformanceProfiler(device)

        profiler.start_epoch()
        profiler.end_epoch(1, 0.5, 0.6)
        profiler.finalize(1000)

        # Save to temp file
        report_path = tmp_path / "performance.json"
        profiler.save_report(str(report_path))

        # Verify file exists and is valid JSON
        assert report_path.exists()
        with open(report_path, 'r') as f:
            data = json.load(f)
            assert 'device' in data
            assert 'epochs' in data
            assert 'total_time' in data

    def test_profiler_print_summary(self, capsys):
        """Test printing performance summary."""
        from utils import PerformanceProfiler

        device = torch.device('cpu')
        profiler = PerformanceProfiler(device)

        profiler.start_epoch()
        profiler.end_epoch(1, 0.5, 0.6)
        profiler.finalize(1000)

        # Print summary
        profiler.print_summary()

        # Check output
        captured = capsys.readouterr()
        assert "PERFORMANCE SUMMARY" in captured.out
        assert "Device: cpu" in captured.out
        assert "Total training time:" in captured.out
