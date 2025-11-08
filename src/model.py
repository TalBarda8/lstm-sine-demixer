"""
LSTM model for sine wave demixer.

Architecture:
  Input: [Batch, SequenceLength=1, InputDim=5]
  LSTM: 1 layer, hidden size = 32
  Output: Linear layer → 1 value
"""

import torch
import torch.nn as nn


class SineDemixerLSTM(nn.Module):
    """
    LSTM-based sine wave demixer.

    Given mixed signal S[t] and one-hot vector C indicating target frequency,
    outputs the clean sine wave for that frequency.
    """

    def __init__(self, input_dim=5, hidden_size=32, num_layers=1, output_dim=1):
        """
        Args:
            input_dim: Input feature dimension (default: 5 = S[t] + 4 one-hot)
            hidden_size: LSTM hidden state size
            num_layers: Number of LSTM layers
            output_dim: Output dimension (default: 1)
        """
        super(SineDemixerLSTM, self).__init__()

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
        """
        # LSTM forward
        lstm_out, hidden = self.lstm(x, hidden)

        # Linear output layer
        output = self.fc(lstm_out)

        return output, hidden

    def init_hidden(self, batch_size, device):
        """
        Initialize hidden and cell states to zero.

        Args:
            batch_size: Batch size
            device: torch.device

        Returns:
            hidden: (h0, c0) tuple of zeros
        """
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)

        return (h0, c0)

    def reset_hidden(self):
        """
        Placeholder for resetting hidden state.
        In practice, call init_hidden() between samples to reset.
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
