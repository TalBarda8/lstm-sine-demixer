"""
Utility functions for LSTM sine wave demixer.

Includes seed setting, logging, and checkpoint management.
"""

import os
import random
import numpy as np
import torch
from pathlib import Path


def set_seed(seed):
    """
    Set random seed for reproducibility.

    Args:
        seed: Random seed value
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
    Save model checkpoint.

    Args:
        model: PyTorch model
        optimizer: PyTorch optimizer
        epoch: Current epoch number
        loss: Current loss value
        path: Path to save checkpoint
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)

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
    """Computes and stores the average and current value."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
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
