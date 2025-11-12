"""
Utility functions for LSTM sine wave demixer.

This module provides helper functions and classes for reproducibility, model
checkpointing, metrics computation, and device management.

Functions:
    set_seed: Set random seeds for reproducibility across all libraries.
    save_checkpoint: Save model and optimizer state to disk.
    load_checkpoint: Load model and optimizer state from disk.
    compute_mse: Compute Mean Squared Error between predictions and targets.
    get_device: Get the best available computing device (CUDA or CPU).

Classes:
    AverageMeter: Utility class for computing and storing running averages.
"""

import os
import random

import numpy as np
import torch


def set_seed(seed):
    """
    Set random seed for reproducibility across all libraries.

    Sets seeds for Python's random module, NumPy, and PyTorch (both CPU and
    CUDA). Also configures PyTorch to use deterministic algorithms.

    Args:
        seed (int): Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def save_checkpoint(model, optimizer, epoch, loss, path):
    """
    Save model checkpoint to disk.

    Creates parent directories if they don't exist. Saves model state dict,
    optimizer state dict, epoch number, and loss value.

    Args:
        model (nn.Module): PyTorch model to save.
        optimizer (torch.optim.Optimizer): PyTorch optimizer to save.
        epoch (int): Current epoch number.
        loss (float): Current loss value.
        path (str): File path to save checkpoint.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)

    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss
    }

    torch.save(checkpoint, path)
    print(f"Checkpoint saved: {path}")


def load_checkpoint(model, optimizer, path):
    """
    Load model checkpoint.

    Args:
        model: PyTorch model
        optimizer: PyTorch optimizer
        path: Path to checkpoint

    Returns:
        epoch: Epoch number from checkpoint
        loss: Loss value from checkpoint
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location='cpu')

    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    epoch = checkpoint.get('epoch', 0)
    loss = checkpoint.get('loss', 0.0)

    print(f"Checkpoint loaded: {path} (epoch={epoch}, loss={loss:.6f})")

    return epoch, loss


class AverageMeter:
    """
    Computes and stores the average and current value.

    This utility class is useful for tracking running averages of metrics
    during training (e.g., loss, accuracy). It maintains the current value,
    sum, count, and computed average.

    Attributes:
        val (float): Most recent value.
        avg (float): Running average of all values.
        sum (float): Sum of all values.
        count (int): Count of values added.

    Example:
        >>> meter = AverageMeter()
        >>> meter.update(0.5)
        >>> meter.update(0.3)
        >>> print(meter.avg)  # Output: 0.4
    """

    def __init__(self):
        """Initialize the average meter."""
        self.reset()

    def reset(self):
        """Reset all statistics to zero."""
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        """
        Update the meter with a new value.

        Args:
            val (float): New value to add.
            n (int, optional): Number of instances this value represents.
                Defaults to 1.
        """
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def compute_mse(predictions, targets):
    """
    Compute Mean Squared Error.

    Args:
        predictions: Model predictions
        targets: Ground truth targets

    Returns:
        mse: Mean squared error
    """
    return np.mean((predictions - targets) ** 2)


def get_device():
    """
    Get the best available device (CUDA > CPU).

    Returns:
        device: torch.device
    """
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using CUDA: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("Using CPU")

    return device
