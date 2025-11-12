"""
Unit tests for train.py module.

Tests cover:
- Data loading
- Training epoch
- Evaluation
"""

import sys
import os
import tempfile
import shutil

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import pytest

from train import load_data, train_epoch, evaluate
from model import create_model


class TestLoadData:
    """Test suite for load_data function."""

    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()

    def teardown_method(self):
        """Clean up test fixtures."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_load_data_success(self):
        """Test successful data loading."""
        # Create fake datasets
        X_train = np.random.randn(100, 5).astype(np.float32)
        y_train = np.random.randn(100).astype(np.float32)
        X_test = np.random.randn(50, 5).astype(np.float32)
        y_test = np.random.randn(50).astype(np.float32)

        # Save to temp directory
        np.savez(os.path.join(self.temp_dir, 'train.npz'), X=X_train, y=y_train)
        np.savez(os.path.join(self.temp_dir, 'test.npz'), X=X_test, y=y_test)

        # Load data
        X_train_loaded, y_train_loaded, X_test_loaded, y_test_loaded, metadata = load_data(self.temp_dir)

        assert X_train_loaded.shape == torch.Size([100, 5])
        assert y_train_loaded.shape == torch.Size([100])
        assert X_test_loaded.shape == torch.Size([50, 5])
        assert y_test_loaded.shape == torch.Size([50])

    def test_load_data_with_metadata(self):
        """Test data loading with metadata."""
        X_train = np.random.randn(100, 5).astype(np.float32)
        y_train = np.random.randn(100).astype(np.float32)
        X_test = np.random.randn(50, 5).astype(np.float32)
        y_test = np.random.randn(50).astype(np.float32)

        np.savez(os.path.join(self.temp_dir, 'train.npz'), X=X_train, y=y_train)
        np.savez(os.path.join(self.temp_dir, 'test.npz'), X=X_test, y=y_test)

        # Create metadata
        metadata_dict = {
            'fs': 1000,
            'tmax': 10.0,
            'freqs': [1.0, 3.0, 5.0, 7.0],
            'n_train': 100,
            'n_test': 50
        }
        np.savez(os.path.join(self.temp_dir, 'metadata.npz'), **metadata_dict)

        X_train_loaded, y_train_loaded, X_test_loaded, y_test_loaded, metadata = load_data(self.temp_dir)

        assert 'fs' in metadata
        assert metadata['fs'] == 1000

    def test_load_data_missing_files(self):
        """Test that missing files raise error."""
        with pytest.raises(FileNotFoundError):
            load_data(self.temp_dir)


class TestTrainEpoch:
    """Test suite for train_epoch function."""

    def test_train_epoch_basic(self):
        """Test basic training epoch."""
        model = create_model()
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        device = torch.device('cpu')

        # Create small dataset
        X = torch.randn(32, 5)
        y = torch.randn(32)
        dataset = TensorDataset(X, y)
        train_loader = DataLoader(dataset, batch_size=8, shuffle=False)

        # Train one epoch
        avg_loss = train_epoch(model, train_loader, criterion, optimizer, device)

        assert isinstance(avg_loss, float)
        assert avg_loss > 0

    def test_train_epoch_reduces_loss(self):
        """Test that training reduces loss over epochs."""
        model = create_model()
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        device = torch.device('cpu')

        # Create simple learnable dataset
        X = torch.randn(64, 5)
        y = torch.randn(64)
        dataset = TensorDataset(X, y)
        train_loader = DataLoader(dataset, batch_size=16, shuffle=False)

        # Train for multiple epochs
        loss1 = train_epoch(model, train_loader, criterion, optimizer, device)
        loss2 = train_epoch(model, train_loader, criterion, optimizer, device)
        loss3 = train_epoch(model, train_loader, criterion, optimizer, device)

        # Loss should generally decrease (allowing some variation)
        assert loss3 < loss1 or loss2 < loss1, \
            "Loss should decrease over training"

    def test_train_epoch_updates_weights(self):
        """Test that training updates model weights."""
        model = create_model()
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        device = torch.device('cpu')

        # Save initial weights
        initial_weights = {name: param.clone() for name, param in model.named_parameters()}

        # Create dataset and train
        X = torch.randn(32, 5)
        y = torch.randn(32)
        dataset = TensorDataset(X, y)
        train_loader = DataLoader(dataset, batch_size=8, shuffle=False)

        train_epoch(model, train_loader, criterion, optimizer, device)

        # Check that weights changed
        weights_changed = False
        for name, param in model.named_parameters():
            if not torch.allclose(param, initial_weights[name]):
                weights_changed = True
                break

        assert weights_changed, "Training should update model weights"


class TestEvaluate:
    """Test suite for evaluate function."""

    def test_evaluate_basic(self):
        """Test basic evaluation."""
        model = create_model()
        criterion = nn.MSELoss()
        device = torch.device('cpu')

        # Create small dataset
        X = torch.randn(32, 5)
        y = torch.randn(32)
        dataset = TensorDataset(X, y)
        data_loader = DataLoader(dataset, batch_size=8, shuffle=False)

        # Evaluate
        avg_loss = evaluate(model, data_loader, criterion, device)

        assert isinstance(avg_loss, float)
        assert avg_loss > 0

    def test_evaluate_no_gradient_update(self):
        """Test that evaluation doesn't update weights."""
        model = create_model()
        criterion = nn.MSELoss()
        device = torch.device('cpu')

        # Save initial weights
        initial_weights = {name: param.clone() for name, param in model.named_parameters()}

        # Create dataset and evaluate
        X = torch.randn(32, 5)
        y = torch.randn(32)
        dataset = TensorDataset(X, y)
        data_loader = DataLoader(dataset, batch_size=8, shuffle=False)

        evaluate(model, data_loader, criterion, device)

        # Check that weights didn't change
        for name, param in model.named_parameters():
            torch.testing.assert_close(param, initial_weights[name],
                msg=f"Evaluation should not update weights for {name}")

    def test_evaluate_deterministic(self):
        """Test that evaluation is deterministic."""
        model = create_model()
        model.eval()
        criterion = nn.MSELoss()
        device = torch.device('cpu')

        # Create dataset
        X = torch.randn(32, 5)
        y = torch.randn(32)
        dataset = TensorDataset(X, y)
        data_loader = DataLoader(dataset, batch_size=8, shuffle=False)

        # Evaluate twice
        loss1 = evaluate(model, data_loader, criterion, device)
        loss2 = evaluate(model, data_loader, criterion, device)

        assert np.isclose(loss1, loss2), \
            "Evaluation should be deterministic"


class TestTrainIntegration:
    """Integration tests for training workflow."""

    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()

    def teardown_method(self):
        """Clean up test fixtures."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_full_training_workflow(self):
        """Test complete training workflow."""
        # Create fake datasets
        X_train = np.random.randn(200, 5).astype(np.float32)
        y_train = np.random.randn(200).astype(np.float32)
        X_test = np.random.randn(50, 5).astype(np.float32)
        y_test = np.random.randn(50).astype(np.float32)

        # Save datasets
        np.savez(os.path.join(self.temp_dir, 'train.npz'), X=X_train, y=y_train)
        np.savez(os.path.join(self.temp_dir, 'test.npz'), X=X_test, y=y_test)

        # Load data
        X_train_loaded, y_train_loaded, X_test_loaded, y_test_loaded, metadata = load_data(self.temp_dir)

        # Create model and training components
        model = create_model()
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        device = torch.device('cpu')

        # Create data loaders
        train_dataset = TensorDataset(X_train_loaded, y_train_loaded)
        test_dataset = TensorDataset(X_test_loaded, y_test_loaded)

        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

        # Train for one epoch
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)

        # Evaluate
        test_loss = evaluate(model, test_loader, criterion, device)

        # Verify results
        assert isinstance(train_loss, float)
        assert isinstance(test_loss, float)
        assert train_loss > 0
        assert test_loss > 0

    def test_load_data_with_metadata_integration(self):
        """Test loading data with metadata in integration."""
        X_train = np.random.randn(100, 5).astype(np.float32)
        y_train = np.random.randn(100).astype(np.float32)
        X_test = np.random.randn(50, 5).astype(np.float32)
        y_test = np.random.randn(50).astype(np.float32)

        np.savez(os.path.join(self.temp_dir, 'train.npz'), X=X_train, y=y_train)
        np.savez(os.path.join(self.temp_dir, 'test.npz'), X=X_test, y=y_test)

        # Create and save metadata
        metadata_dict = {
            'fs': 1000,
            'tmax': 10.0,
            'freqs': np.array([1.0, 3.0, 5.0, 7.0]),
            'n_train': 100,
            'n_test': 50,
            'train_seed': 1,
            'test_seed': 2
        }
        np.savez(os.path.join(self.temp_dir, 'metadata.npz'), **metadata_dict)

        # Load data
        X_train_loaded, y_train_loaded, X_test_loaded, y_test_loaded, metadata = load_data(self.temp_dir)

        # Verify metadata was loaded
        assert 'fs' in metadata
        assert metadata['fs'] == 1000
        assert 'freqs' in metadata
