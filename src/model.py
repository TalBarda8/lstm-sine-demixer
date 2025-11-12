"""
LSTM model for sine wave demixer.

This module implements the LSTM-based neural network architecture for extracting
individual sine wave components from mixed signals. The model uses a single-layer
LSTM followed by a linear output layer.

Architecture:
    Input: [Batch, SequenceLength=1, InputDim=5]
    LSTM: 1 layer, hidden_size=32
    Linear: hidden_size → 1
    Output: Predicted sine value (scalar)

Classes:
    SineDemixerLSTM: LSTM-based sine wave demixer model.

Functions:
    create_model: Factory function for model instantiation.
"""

import torch
import torch.nn as nn


class SineDemixerLSTM(nn.Module):
    """
    LSTM-based sine wave demixer.

    Given mixed signal S[t] and one-hot vector C indicating target frequency,
    outputs the clean sine wave for that frequency. The model processes each
    time step independently (sequence length = 1) to prevent temporal leakage.

    Attributes:
        input_dim (int): Input feature dimension (S[t] + 4 one-hot components).
        hidden_size (int): LSTM hidden state size.
        num_layers (int): Number of LSTM layers.
        output_dim (int): Output dimension (predicted sine value).
        lstm (nn.LSTM): LSTM layer.
        fc (nn.Linear): Fully connected output layer.
    """

    def __init__(self, input_dim=5, hidden_size=32, num_layers=1, output_dim=1):
        """
        Initialize the LSTM sine demixer model.

        Args:
            input_dim (int, optional): Input feature dimension. Defaults to 5
                (S[t] + 4 one-hot components).
            hidden_size (int, optional): LSTM hidden state size. Defaults to 32.
            num_layers (int, optional): Number of LSTM layers. Defaults to 1.
            output_dim (int, optional): Output dimension. Defaults to 1.

        Raises:
            ValueError: If dimensions or layers are invalid.
            TypeError: If arguments are not integers.
        """
        super(SineDemixerLSTM, self).__init__()

        # Validate input_dim
        if not isinstance(input_dim, int):
            raise TypeError(f"input_dim must be an integer, got {type(input_dim).__name__}")
        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")

        # Validate hidden_size
        if not isinstance(hidden_size, int):
            raise TypeError(f"hidden_size must be an integer, got {type(hidden_size).__name__}")
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}")

        # Validate num_layers
        if not isinstance(num_layers, int):
            raise TypeError(f"num_layers must be an integer, got {type(num_layers).__name__}")
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")

        # Validate output_dim
        if not isinstance(output_dim, int):
            raise TypeError(f"output_dim must be an integer, got {type(output_dim).__name__}")
        if output_dim <= 0:
            raise ValueError(f"output_dim must be positive, got {output_dim}")

        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_dim = output_dim

        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        # Output layer
        self.fc = nn.Linear(hidden_size, output_dim)

    def forward(self, x, hidden=None):
        """
        Forward pass.

        Args:
            x: Input tensor, shape (batch, seq_len, input_dim)
            hidden: Optional (h, c) tuple for LSTM hidden state
                   If None, LSTM uses zero initialization

        Returns:
            output: Predicted sine values, shape (batch, seq_len, output_dim)
            hidden: Updated (h, c) tuple

        Raises:
            ValueError: If input shape is invalid or contains NaN/inf.
            TypeError: If input is not a torch.Tensor.
        """
        # Validate input type
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"Input must be a torch.Tensor, got {type(x).__name__}")

        # Validate input shape
        if x.dim() != 3:
            raise ValueError(
                f"Input must be 3D (batch, seq_len, input_dim), got shape {x.shape}"
            )

        batch_size, seq_len, input_dim = x.shape

        if input_dim != self.input_dim:
            raise ValueError(
                f"Input dimension mismatch: expected {self.input_dim}, got {input_dim}"
            )

        # Check for NaN or inf values
        if torch.isnan(x).any():
            raise ValueError("Input contains NaN values")
        if torch.isinf(x).any():
            raise ValueError("Input contains infinite values")

        # LSTM forward
        lstm_out, hidden = self.lstm(x, hidden)

        # Linear output layer
        output = self.fc(lstm_out)

        return output, hidden

    def init_hidden(self, batch_size, device):
        """
        Initialize hidden and cell states to zero.

        Note: This method is provided for completeness but is typically not
        used in practice. Instead, pass hidden=None to forward() to let
        PyTorch automatically initialize states to zero.

        Args:
            batch_size (int): Batch size.
            device (torch.device): Device for tensor allocation.

        Returns:
            tuple: (h0, c0) tuple of zero-initialized hidden and cell states,
                each with shape (num_layers, batch_size, hidden_size).
        """
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)

        return (h0, c0)

    def reset_hidden(self):
        """
        Placeholder method for resetting hidden state.

        Note: This model doesn't maintain persistent hidden state internally.
        Hidden states are managed externally and reset by passing hidden=None
        to forward(). This method exists for API compatibility but performs
        no operation.
        """
        pass


def create_model(input_dim=5, hidden_size=32, num_layers=1, output_dim=1):
    """
    Factory function to create SineDemixerLSTM model.

    Args:
        input_dim: Input feature dimension
        hidden_size: LSTM hidden size
        num_layers: Number of LSTM layers
        output_dim: Output dimension

    Returns:
        model: SineDemixerLSTM instance
    """
    model = SineDemixerLSTM(
        input_dim=input_dim,
        hidden_size=hidden_size,
        num_layers=num_layers,
        output_dim=output_dim
    )

    return model


if __name__ == '__main__':
    # Test model creation and forward pass
    print("Testing SineDemixerLSTM model...")

    model = create_model(input_dim=5, hidden_size=32, num_layers=1, output_dim=1)
    print(f"Model created: {model}")

    # Test input
    batch_size = 4
    seq_len = 1
    input_dim = 5

    x = torch.randn(batch_size, seq_len, input_dim)
    print(f"\nInput shape: {x.shape}")

    # Forward pass without hidden state (auto-initialized to zero)
    output, hidden = model(x)
    print(f"Output shape: {output.shape}")
    print(f"Hidden state shapes: h={hidden[0].shape}, c={hidden[1].shape}")

    # Forward pass with explicit hidden state
    hidden_init = model.init_hidden(batch_size, x.device)
    output, hidden = model(x, hidden_init)
    print(f"\nWith explicit init:")
    print(f"Output shape: {output.shape}")

    print("\nModel test passed!")
