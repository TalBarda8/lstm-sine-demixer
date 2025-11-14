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

    Raises:
        PermissionError: If lacking write permissions.
        OSError: If disk is full or other I/O error occurs.
    """
    # Create parent directory
    try:
        parent_dir = os.path.dirname(path)
        if parent_dir:  # Only create if path has a directory component
            os.makedirs(parent_dir, exist_ok=True)
    except PermissionError:
        raise PermissionError(f"Permission denied to create directory: {parent_dir}")
    except Exception as e:
        raise OSError(f"Failed to create checkpoint directory: {e}")

    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss
    }

    try:
        torch.save(checkpoint, path)
        print(f"Checkpoint saved: {path}")
    except PermissionError:
        raise PermissionError(f"Permission denied to write checkpoint: {path}")
    except OSError as e:
        raise OSError(f"Failed to save checkpoint (disk full?): {e}")
    except Exception as e:
        raise RuntimeError(f"Unexpected error saving checkpoint: {e}")


def load_checkpoint(model, optimizer, path):
    """
    Load model checkpoint.

    Args:
        model: PyTorch model
        optimizer: PyTorch optimizer (can be None)
        path: Path to checkpoint

    Returns:
        epoch: Epoch number from checkpoint
        loss: Loss value from checkpoint

    Raises:
        FileNotFoundError: If checkpoint file doesn't exist.
        RuntimeError: If checkpoint is corrupted or incompatible.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    try:
        checkpoint = torch.load(path, map_location='cpu')
    except Exception as e:
        raise RuntimeError(f"Failed to load checkpoint (corrupted file?): {e}")

    # Validate checkpoint format
    if not isinstance(checkpoint, dict):
        raise RuntimeError(
            f"Invalid checkpoint format: expected dict, got {type(checkpoint).__name__}"
        )

    if 'model_state_dict' not in checkpoint:
        raise RuntimeError("Checkpoint missing 'model_state_dict' key")

    # Try to load model state
    try:
        model.load_state_dict(checkpoint['model_state_dict'])
    except Exception as e:
        raise RuntimeError(
            f"Failed to load model state (architecture mismatch?): {e}"
        )

    # Load optimizer state if provided
    if optimizer is not None:
        if 'optimizer_state_dict' in checkpoint:
            try:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            except Exception as e:
                print(f"Warning: Failed to load optimizer state: {e}")
        else:
            print("Warning: Checkpoint doesn't contain optimizer state")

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

        Raises:
            ValueError: If val or n are invalid.
        """
        # Validate inputs
        if not isinstance(val, (int, float)):
            raise TypeError(f"val must be numeric, got {type(val).__name__}")
        if not isinstance(n, int):
            raise TypeError(f"n must be an integer, got {type(n).__name__}")
        if n <= 0:
            raise ValueError(f"n must be positive, got {n}")

        # Check for NaN or inf
        if np.isnan(val):
            raise ValueError("val is NaN")
        if np.isinf(val):
            raise ValueError("val is infinite")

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


def get_device(use_gpu='auto'):
    """
    Get the best available device with optional GPU support.

    Priority: CUDA > MPS (Apple Silicon) > CPU

    Args:
        use_gpu (str): GPU usage mode
            - 'auto': Automatically select best available device (default)
            - 'cuda': Force CUDA GPU (fails if not available)
            - 'mps': Force MPS (Apple Silicon) (fails if not available)
            - 'cpu': Force CPU usage
            - 'yes': Same as 'auto' (backward compatibility)
            - 'no': Force CPU

    Returns:
        device: torch.device

    Raises:
        RuntimeError: If forced device is not available
    """
    use_gpu = use_gpu.lower()

    # Handle 'yes'/'no' for backward compatibility
    if use_gpu == 'yes':
        use_gpu = 'auto'
    elif use_gpu == 'no':
        use_gpu = 'cpu'

    # Force CPU
    if use_gpu == 'cpu':
        device = torch.device('cpu')
        print("🖥️  Using CPU (forced)")
        return device

    # Force CUDA
    if use_gpu == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        device = torch.device('cuda')
        print(f"🚀 Using CUDA: {torch.cuda.get_device_name(0)}")
        return device

    # Force MPS
    if use_gpu == 'mps':
        if not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):
            raise RuntimeError("MPS requested but not available")
        device = torch.device('mps')
        print("🍎 Using MPS (Apple Silicon)")
        return device

    # Auto-detect best device
    if use_gpu == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"🚀 Using CUDA: {torch.cuda.get_device_name(0)}")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device('mps')
            print("🍎 Using MPS (Apple Silicon)")
        else:
            device = torch.device('cpu')
            print("🖥️  Using CPU")
        return device

    # Invalid option
    raise ValueError(
        f"Invalid use_gpu option: '{use_gpu}'. "
        f"Valid options: 'auto', 'cuda', 'mps', 'cpu', 'yes', 'no'"
    )


class PerformanceProfiler:
    """
    Performance profiler for tracking training and inference performance.

    Tracks timing, memory usage, and generates performance reports.
    """

    def __init__(self, device):
        """
        Initialize the performance profiler.

        Args:
            device: torch.device to monitor
        """
        self.device = device
        self.metrics = {
            'device': str(device),
            'epochs': [],
            'total_time': 0.0,
            'avg_epoch_time': 0.0,
            'training_samples_per_sec': 0.0,
        }

        # Device-specific metrics
        if device.type == 'cuda':
            self.metrics['gpu_name'] = torch.cuda.get_device_name(0)
            self.metrics['gpu_memory_allocated_mb'] = []
            self.metrics['gpu_memory_reserved_mb'] = []

    def start_epoch(self):
        """Start timing an epoch."""
        import time
        self.epoch_start_time = time.perf_counter()

    def end_epoch(self, epoch, train_loss, test_loss):
        """
        End timing an epoch and record metrics.

        Args:
            epoch: Epoch number
            train_loss: Training loss
            test_loss: Test loss
        """
        import time
        epoch_time = time.perf_counter() - self.epoch_start_time

        epoch_metrics = {
            'epoch': epoch,
            'train_loss': float(train_loss),
            'test_loss': float(test_loss),
            'time_seconds': epoch_time
        }

        # Record GPU memory if using CUDA
        if self.device.type == 'cuda':
            allocated_mb = torch.cuda.memory_allocated(0) / 1024 / 1024
            reserved_mb = torch.cuda.memory_reserved(0) / 1024 / 1024
            epoch_metrics['gpu_memory_allocated_mb'] = allocated_mb
            epoch_metrics['gpu_memory_reserved_mb'] = reserved_mb

        self.metrics['epochs'].append(epoch_metrics)

    def finalize(self, total_samples):
        """
        Finalize metrics after training completes.

        Args:
            total_samples: Total number of training samples
        """
        if self.metrics['epochs']:
            self.metrics['total_time'] = sum(e['time_seconds'] for e in self.metrics['epochs'])
            self.metrics['avg_epoch_time'] = self.metrics['total_time'] / len(self.metrics['epochs'])
            self.metrics['training_samples_per_sec'] = total_samples * len(self.metrics['epochs']) / self.metrics['total_time']

            # Average GPU memory if applicable
            if self.device.type == 'cuda':
                gpu_mem = [e.get('gpu_memory_allocated_mb', 0) for e in self.metrics['epochs']]
                self.metrics['avg_gpu_memory_allocated_mb'] = sum(gpu_mem) / len(gpu_mem)

    def save_report(self, filepath):
        """
        Save performance report to JSON file.

        Args:
            filepath: Path to save JSON file
        """
        import json
        import os

        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)

        with open(filepath, 'w') as f:
            json.dump(self.metrics, f, indent=2)

        print(f"📊 Performance report saved: {filepath}")

    def print_summary(self):
        """Print a summary of performance metrics to console."""
        print(f"\n{'='*70}")
        print(f"⚡ PERFORMANCE SUMMARY")
        print(f"{'='*70}")
        print(f"\n🖥️  Device: {self.metrics['device']}")

        if 'gpu_name' in self.metrics:
            print(f"🚀 GPU: {self.metrics['gpu_name']}")

        print(f"\n⏱️  Timing:")
        print(f"   Total training time:  {self.metrics['total_time']:.2f}s")
        print(f"   Average epoch time:   {self.metrics['avg_epoch_time']:.2f}s")
        print(f"   Training throughput:  {self.metrics['training_samples_per_sec']:.0f} samples/sec")

        if self.device.type == 'cuda' and 'avg_gpu_memory_allocated_mb' in self.metrics:
            print(f"\n💾 GPU Memory:")
            print(f"   Average allocated:    {self.metrics['avg_gpu_memory_allocated_mb']:.1f} MB")

        print(f"{'='*70}\n")
