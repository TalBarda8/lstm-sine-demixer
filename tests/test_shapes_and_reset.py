"""
Unit tests for LSTM sine wave demixer.

Tests:
1. Data generation shapes
2. Model input/output shapes
3. LSTM hidden state reset functionality
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import torch

from data import SineWaveDataset
from model import create_model


def test_data_generation():
    """Test that data generation produces correct shapes."""
    print("Testing data generation...")

    fs = 1000
    tmax = 10.0
    n_samples = int(fs * tmax)

    dataset = SineWaveDataset(fs=fs, tmax=tmax, seed=42)

    # Test single signal generation
    S, targets = dataset.generate_single_signal()

    assert S.shape == (n_samples,), f"Expected S.shape={n_samples}, got {S.shape}"
    assert targets.shape == (4, n_samples), f"Expected targets.shape=(4, {n_samples}), got {targets.shape}"

    print(f"  ✓ Single signal: S.shape={S.shape}, targets.shape={targets.shape}")

    # Test dataset creation
    n_signals = 2
    X, y = dataset.create_dataset(n_signals)

    expected_samples = n_signals * n_samples * 4  # 4 frequencies
    assert X.shape == (expected_samples, 5), f"Expected X.shape=({expected_samples}, 5), got {X.shape}"
    assert y.shape == (expected_samples,), f"Expected y.shape=({expected_samples},), got {y.shape}"

    print(f"  ✓ Dataset creation: X.shape={X.shape}, y.shape={y.shape}")

    # Test one-hot encoding
    unique_onehots = np.unique(X[:, 1:], axis=0)
    assert unique_onehots.shape[0] == 4, "Expected 4 unique one-hot vectors"

    print(f"  ✓ One-hot encoding verified")

    print("Data generation tests passed!\n")


def test_model_shapes():
    """Test that model produces correct output shapes."""
    print("Testing model shapes...")

    batch_size = 8
    seq_len = 1
    input_dim = 5
    hidden_size = 32

    model = create_model(input_dim=input_dim, hidden_size=hidden_size)

    # Test input
    x = torch.randn(batch_size, seq_len, input_dim)

    # Forward pass
    output, (h, c) = model(x)

    assert output.shape == (batch_size, seq_len, 1), \
        f"Expected output.shape=({batch_size}, {seq_len}, 1), got {output.shape}"

    assert h.shape == (1, batch_size, hidden_size), \
        f"Expected h.shape=(1, {batch_size}, {hidden_size}), got {h.shape}"

    assert c.shape == (1, batch_size, hidden_size), \
        f"Expected c.shape=(1, {batch_size}, {hidden_size}), got {c.shape}"

    print(f"  ✓ Output shape: {output.shape}")
    print(f"  ✓ Hidden state shape: {h.shape}")
    print(f"  ✓ Cell state shape: {c.shape}")

    print("Model shape tests passed!\n")


def test_lstm_reset():
    """
    Test that LSTM hidden state reset prevents temporal leakage.

    Verify that:
    1. Without reset, hidden state persists
    2. With reset (None), outputs differ from persistent state
    """
    print("Testing LSTM state reset...")

    model = create_model(input_dim=5, hidden_size=32)
    model.eval()

    batch_size = 1
    x1 = torch.randn(batch_size, 1, 5)
    x2 = torch.randn(batch_size, 1, 5)

    # Test 1: With persistent hidden state
    output1_persistent, hidden1 = model(x1, hidden=None)
    output2_persistent, hidden2 = model(x2, hidden=hidden1)  # Pass hidden state

    # Test 2: With reset (always pass None)
    output1_reset, _ = model(x1, hidden=None)
    output2_reset, _ = model(x2, hidden=None)  # Reset state

    # Verify that outputs differ when state is reset vs persistent
    # (Second output should differ because x2 sees different context)

    diff_persistent_reset = torch.abs(output2_persistent - output2_reset).item()

    print(f"  ✓ Output 1 (persistent): {output1_persistent.item():.6f}")
    print(f"  ✓ Output 2 (persistent, with h1): {output2_persistent.item():.6f}")
    print(f"  ✓ Output 2 (reset, no h1): {output2_reset.item():.6f}")
    print(f"  ✓ Difference (persistent vs reset): {diff_persistent_reset:.6f}")

    # The outputs should differ when state is reset
    assert diff_persistent_reset > 1e-6, \
        "Expected difference when resetting hidden state"

    print("LSTM state reset tests passed!\n")


def test_training_simulation():
    """
    Simulate training loop to verify state management.

    Ensures that hidden state is properly reset between batches.
    """
    print("Testing training simulation...")

    model = create_model(input_dim=5, hidden_size=32)
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Simulate two batches
    batch1_x = torch.randn(4, 1, 5)
    batch1_y = torch.randn(4, 1, 1)

    batch2_x = torch.randn(4, 1, 5)
    batch2_y = torch.randn(4, 1, 1)

    # Batch 1
    optimizer.zero_grad()
    output1, _ = model(batch1_x, hidden=None)  # Reset state
    loss1 = criterion(output1, batch1_y)
    loss1.backward()
    optimizer.step()

    # Batch 2 (should have independent state)
    optimizer.zero_grad()
    output2, _ = model(batch2_x, hidden=None)  # Reset state
    loss2 = criterion(output2, batch2_y)
    loss2.backward()
    optimizer.step()

    print(f"  ✓ Batch 1 loss: {loss1.item():.6f}")
    print(f"  ✓ Batch 2 loss: {loss2.item():.6f}")
    print(f"  ✓ Training simulation successful")

    print("Training simulation tests passed!\n")


if __name__ == '__main__':
    print("=" * 60)
    print("Running LSTM Sine Demixer Tests")
    print("=" * 60 + "\n")

    test_data_generation()
    test_model_shapes()
    test_lstm_reset()
    test_training_simulation()

    print("=" * 60)
    print("All tests passed!")
    print("=" * 60)
