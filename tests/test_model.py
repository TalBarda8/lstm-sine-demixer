"""
Comprehensive unit tests for model.py module.

Tests cover:
- Model initialization
- Forward pass with different inputs
- Hidden state management
- Model configurations
- Device handling
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
import pytest

from model import SineDemixerLSTM, create_model


class TestSineDemixerLSTM:
    """Test suite for SineDemixerLSTM class."""

    def test_model_initialization_default(self):
        """Test model initialization with default parameters."""
        model = SineDemixerLSTM()

        assert model.input_dim == 5
        assert model.hidden_size == 32
        assert model.num_layers == 1
        assert model.output_dim == 1

    def test_model_initialization_custom(self):
        """Test model initialization with custom parameters."""
        input_dim = 10
        hidden_size = 64
        num_layers = 2
        output_dim = 3

        model = SineDemixerLSTM(
            input_dim=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            output_dim=output_dim
        )

        assert model.input_dim == input_dim
        assert model.hidden_size == hidden_size
        assert model.num_layers == num_layers
        assert model.output_dim == output_dim

    def test_forward_pass_shapes(self):
        """Test forward pass produces correct output shapes."""
        model = SineDemixerLSTM()
        batch_size = 16
        seq_len = 1
        input_dim = 5

        x = torch.randn(batch_size, seq_len, input_dim)
        output, (h, c) = model(x)

        assert output.shape == (batch_size, seq_len, 1)
        assert h.shape == (1, batch_size, 32)
        assert c.shape == (1, batch_size, 32)

    def test_forward_pass_with_none_hidden(self):
        """Test forward pass with hidden=None (state reset)."""
        model = SineDemixerLSTM()
        x = torch.randn(4, 1, 5)

        output, (h, c) = model(x, hidden=None)

        assert output is not None
        assert h is not None
        assert c is not None

    def test_forward_pass_with_provided_hidden(self):
        """Test forward pass with provided hidden state."""
        model = SineDemixerLSTM()
        batch_size = 4
        x = torch.randn(batch_size, 1, 5)

        # First forward pass
        output1, hidden1 = model(x, hidden=None)

        # Second forward pass with persisted state
        output2, hidden2 = model(x, hidden=hidden1)

        assert output2 is not None
        assert hidden2 is not None

    def test_hidden_state_persistence(self):
        """Test that hidden state affects subsequent outputs."""
        model = SineDemixerLSTM()
        model.eval()

        x1 = torch.randn(1, 1, 5)
        x2 = torch.randn(1, 1, 5)

        # With state persistence
        output1_persist, hidden1 = model(x1, hidden=None)
        output2_persist, hidden2 = model(x2, hidden=hidden1)

        # With state reset
        output1_reset, _ = model(x1, hidden=None)
        output2_reset, _ = model(x2, hidden=None)

        # Outputs should differ
        assert not torch.allclose(output2_persist, output2_reset), \
            "Persisted state should affect output"

    def test_batch_processing(self):
        """Test that model can process different batch sizes."""
        model = SineDemixerLSTM()

        for batch_size in [1, 4, 16, 32, 64]:
            x = torch.randn(batch_size, 1, 5)
            output, _ = model(x, hidden=None)
            assert output.shape == (batch_size, 1, 1)

    def test_model_parameters_count(self):
        """Test that model has reasonable number of parameters."""
        model = SineDemixerLSTM()
        total_params = sum(p.numel() for p in model.parameters())

        # LSTM parameters + Linear layer parameters
        # Expected: ~4 * (5 * 32 + 32 * 32 + 32) for LSTM + 32 * 1 + 1 for Linear
        assert total_params > 0, "Model should have parameters"
        assert total_params < 100000, "Model should not be too large"

    def test_model_trainable_parameters(self):
        """Test that all model parameters are trainable."""
        model = SineDemixerLSTM()

        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())

        assert trainable_params == total_params, \
            "All parameters should be trainable by default"

    def test_model_eval_mode(self):
        """Test that model can be set to eval mode."""
        model = SineDemixerLSTM()

        model.eval()
        assert not model.training, "Model should be in eval mode"

        model.train()
        assert model.training, "Model should be in train mode"

    def test_model_gradient_flow(self):
        """Test that gradients flow through the model."""
        model = SineDemixerLSTM()
        model.train()

        x = torch.randn(4, 1, 5, requires_grad=True)
        y_true = torch.randn(4, 1, 1)

        output, _ = model(x, hidden=None)
        loss = torch.nn.functional.mse_loss(output, y_true)
        loss.backward()

        # Check that model parameters have gradients
        for name, param in model.named_parameters():
            assert param.grad is not None, \
                f"Parameter {name} should have gradients"


class TestCreateModel:
    """Test suite for create_model factory function."""

    def test_create_model_default(self):
        """Test create_model with default parameters."""
        model = create_model()

        assert isinstance(model, SineDemixerLSTM)
        assert model.input_dim == 5
        assert model.hidden_size == 32

    def test_create_model_custom(self):
        """Test create_model with custom parameters."""
        model = create_model(input_dim=10, hidden_size=64)

        assert model.input_dim == 10
        assert model.hidden_size == 64

    def test_create_model_multiple_layers(self):
        """Test create_model with multiple LSTM layers."""
        model = create_model(num_layers=2)

        assert model.num_layers == 2

    def test_create_model_output_type(self):
        """Test that create_model returns correct type."""
        model = create_model()

        assert isinstance(model, torch.nn.Module)
        assert isinstance(model, SineDemixerLSTM)


class TestModelArchitecture:
    """Test suite for model architecture details."""

    def test_lstm_layer_exists(self):
        """Test that LSTM layer is properly initialized."""
        model = SineDemixerLSTM()

        assert hasattr(model, 'lstm')
        assert isinstance(model.lstm, torch.nn.LSTM)

    def test_linear_layer_exists(self):
        """Test that Linear layer is properly initialized."""
        model = SineDemixerLSTM()

        assert hasattr(model, 'fc')
        assert isinstance(model.fc, torch.nn.Linear)

    def test_lstm_bidirectional_false(self):
        """Test that LSTM is not bidirectional."""
        model = SineDemixerLSTM()

        # LSTM should be unidirectional
        assert model.lstm.bidirectional is False

    def test_model_forward_deterministic_eval(self):
        """Test that forward pass is deterministic in eval mode."""
        model = SineDemixerLSTM()
        model.eval()

        x = torch.randn(4, 1, 5)

        with torch.no_grad():
            output1, _ = model(x, hidden=None)
            output2, _ = model(x, hidden=None)

        torch.testing.assert_close(output1, output2,
            msg="Same input should produce same output in eval mode")

    def test_model_different_sequence_lengths(self):
        """Test that model can handle different sequence lengths."""
        model = SineDemixerLSTM()

        for seq_len in [1, 5, 10, 20]:
            x = torch.randn(4, seq_len, 5)
            output, (h, c) = model(x, hidden=None)
            assert output.shape == (4, seq_len, 1)

    def test_model_with_zero_input(self):
        """Test model behavior with zero input."""
        model = SineDemixerLSTM()

        x = torch.zeros(4, 1, 5)
        output, _ = model(x, hidden=None)

        assert output.shape == (4, 1, 1)
        assert not torch.isnan(output).any(), "Output should not contain NaN"

    def test_model_with_large_input(self):
        """Test model behavior with large input values."""
        model = SineDemixerLSTM()

        x = torch.randn(4, 1, 5) * 100  # Large values
        output, _ = model(x, hidden=None)

        assert not torch.isnan(output).any(), "Output should not contain NaN"
        assert not torch.isinf(output).any(), "Output should not contain Inf"

    def test_model_output_range(self):
        """Test that model outputs are in reasonable range."""
        model = SineDemixerLSTM()
        model.eval()

        x = torch.randn(100, 1, 5)

        with torch.no_grad():
            output, _ = model(x, hidden=None)

        # Outputs should be bounded for untrained model
        assert torch.abs(output).max() < 100, \
            "Untrained model outputs should be reasonably bounded"

    def test_init_hidden(self):
        """Test init_hidden method."""
        model = SineDemixerLSTM()
        batch_size = 8
        device = torch.device('cpu')

        h, c = model.init_hidden(batch_size, device)

        assert h.shape == (1, batch_size, 32)
        assert c.shape == (1, batch_size, 32)
        assert torch.allclose(h, torch.zeros_like(h))
        assert torch.allclose(c, torch.zeros_like(c))

    def test_init_hidden_different_layers(self):
        """Test init_hidden with different number of layers."""
        model = SineDemixerLSTM(num_layers=2)
        batch_size = 4
        device = torch.device('cpu')

        h, c = model.init_hidden(batch_size, device)

        assert h.shape == (2, batch_size, 32)
        assert c.shape == (2, batch_size, 32)

    def test_reset_hidden(self):
        """Test reset_hidden placeholder method."""
        model = SineDemixerLSTM()

        # Should not raise any error
        model.reset_hidden()

    def test_forward_with_init_hidden(self):
        """Test forward pass with explicitly initialized hidden state."""
        model = SineDemixerLSTM()
        batch_size = 4
        device = torch.device('cpu')

        x = torch.randn(batch_size, 1, 5)
        hidden_init = model.init_hidden(batch_size, device)

        output, hidden = model(x, hidden_init)

        assert output.shape == (batch_size, 1, 1)
        assert hidden[0].shape == (1, batch_size, 32)
        assert hidden[1].shape == (1, batch_size, 32)
