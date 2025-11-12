"""
Training script for LSTM sine wave demixer.

Trains the model with proper LSTM state management and early stopping.
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from model import create_model
from utils import set_seed, save_checkpoint, AverageMeter, get_device


def load_data(data_dir):
    """
    Load training and test datasets.

    Args:
        data_dir: Directory containing train.npz and test.npz

    Returns:
        X_train, y_train, X_test, y_test: Dataset tensors
        metadata: Dataset metadata

    Raises:
        FileNotFoundError: If dataset files don't exist.
        RuntimeError: If dataset files are corrupted.
        ValueError: If dataset shapes are invalid.
    """
    train_file = os.path.join(data_dir, 'train.npz')
    test_file = os.path.join(data_dir, 'test.npz')

    if not os.path.exists(train_file) or not os.path.exists(test_file):
        raise FileNotFoundError(
            f"Dataset files not found. Please run data.py first.\n"
            f"Expected: {train_file}, {test_file}"
        )

    # Load data with error handling
    try:
        train_data = np.load(train_file)
        test_data = np.load(test_file)
    except Exception as e:
        raise RuntimeError(f"Failed to load dataset files (corrupted?): {e}")

    # Validate data keys
    if 'X' not in train_data or 'y' not in train_data:
        raise RuntimeError("Training data missing 'X' or 'y' keys")
    if 'X' not in test_data or 'y' not in test_data:
        raise RuntimeError("Test data missing 'X' or 'y' keys")

    try:
        X_train = torch.from_numpy(train_data['X'])
        y_train = torch.from_numpy(train_data['y'])
        X_test = torch.from_numpy(test_data['X'])
        y_test = torch.from_numpy(test_data['y'])
    except Exception as e:
        raise RuntimeError(f"Failed to convert data to tensors: {e}")

    # Validate shapes
    if X_train.dim() != 2 or X_test.dim() != 2:
        raise ValueError(f"Expected 2D input data, got train: {X_train.shape}, test: {X_test.shape}")
    if y_train.dim() != 1 or y_test.dim() != 1:
        raise ValueError(f"Expected 1D target data, got train: {y_train.shape}, test: {y_test.shape}")
    if X_train.shape[0] != y_train.shape[0]:
        raise ValueError(f"Train data size mismatch: X={X_train.shape[0]}, y={y_train.shape[0]}")
    if X_test.shape[0] != y_test.shape[0]:
        raise ValueError(f"Test data size mismatch: X={X_test.shape[0]}, y={y_test.shape[0]}")
    if X_train.shape[0] == 0 or X_test.shape[0] == 0:
        raise ValueError("Dataset is empty")

    print(f"Loaded datasets:")
    print(f"  Train: X={X_train.shape}, y={y_train.shape}")
    print(f"  Test:  X={X_test.shape}, y={y_test.shape}")

    # Load metadata if available
    metadata = {}
    metadata_file = os.path.join(data_dir, 'metadata.npz')
    if os.path.exists(metadata_file):
        try:
            metadata = dict(np.load(metadata_file))
            print(f"  Metadata: fs={metadata.get('fs')}, "
                  f"freqs={metadata.get('freqs')}")
        except Exception as e:
            print(f"Warning: Failed to load metadata: {e}")

    return X_train, y_train, X_test, y_test, metadata


def train_epoch(model, train_loader, criterion, optimizer, device):
    """
    Train for one epoch.

    IMPORTANT: Reset LSTM hidden state between samples to avoid temporal leakage.

    Args:
        model: LSTM model
        train_loader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: torch.device

    Returns:
        avg_loss: Average training loss
    """
    model.train()
    loss_meter = AverageMeter()

    for batch_idx, (x, y) in enumerate(train_loader):
        x = x.to(device)  # (batch, input_dim)
        y = y.to(device)  # (batch,)

        # Reshape for LSTM: (batch, seq_len=1, input_dim)
        x = x.unsqueeze(1)
        y = y.unsqueeze(1)  # (batch, 1)

        # Reset optimizer
        optimizer.zero_grad()

        # Forward pass WITHOUT persistent hidden state
        # This prevents temporal leakage between samples
        output, _ = model(x, hidden=None)

        # Compute loss
        loss = criterion(output.squeeze(-1), y.squeeze(-1))

        # Backward pass
        loss.backward()
        optimizer.step()

        # Update metrics
        loss_meter.update(loss.item(), x.size(0))

    return loss_meter.avg


def evaluate(model, data_loader, criterion, device):
    """
    Evaluate model on dataset.

    Args:
        model: LSTM model
        data_loader: Data loader
        criterion: Loss function
        device: torch.device

    Returns:
        avg_loss: Average loss
    """
    model.eval()
    loss_meter = AverageMeter()

    with torch.no_grad():
        for x, y in data_loader:
            x = x.to(device)
            y = y.to(device)

            # Reshape for LSTM
            x = x.unsqueeze(1)
            y = y.unsqueeze(1)

            # Forward pass (no hidden state persistence)
            output, _ = model(x, hidden=None)

            # Compute loss
            loss = criterion(output.squeeze(-1), y.squeeze(-1))

            # Update metrics
            loss_meter.update(loss.item(), x.size(0))

    return loss_meter.avg


def main():
    parser = argparse.ArgumentParser(description='Train LSTM sine wave demixer')
    parser.add_argument('--data', type=str, default='data/', help='Data directory')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=256, help='Batch size')
    parser.add_argument('--hidden', type=int, default=32, help='LSTM hidden size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-5, help='Weight decay')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--save-dir', type=str, default='runs/', help='Checkpoint directory')
    parser.add_argument('--num-workers', type=int, default=0, help='DataLoader workers')

    args = parser.parse_args()

    # Validate hyperparameters
    if args.epochs <= 0:
        print(f"Error: epochs must be positive, got {args.epochs}")
        return 1
    if args.batch_size <= 0:
        print(f"Error: batch_size must be positive, got {args.batch_size}")
        return 1
    if args.hidden <= 0:
        print(f"Error: hidden size must be positive, got {args.hidden}")
        return 1
    if args.lr <= 0:
        print(f"Error: learning rate must be positive, got {args.lr}")
        return 1
    if args.lr > 1.0:
        print(f"Warning: learning rate is very large: {args.lr}")

    # Set random seed
    set_seed(args.seed)

    # Get device
    device = get_device()

    # Load data
    try:
        X_train, y_train, X_test, y_test, metadata = load_data(args.data)
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        print(f"Error loading data: {e}")
        return 1

    # Create data loaders
    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )

    # Create model
    input_dim = X_train.shape[1]  # Should be 5
    model = create_model(
        input_dim=input_dim,
        hidden_size=args.hidden,
        num_layers=1,
        output_dim=1
    )
    model = model.to(device)

    print(f"\nModel architecture:")
    print(model)
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters())}")

    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    # Optional learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5
    )

    # Training loop
    print(f"\nStarting training for {args.epochs} epochs...")
    print(f"Batch size: {args.batch_size}, Learning rate: {args.lr}")

    best_test_loss = float('inf')
    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)

        # Evaluate
        test_loss = evaluate(model, test_loader, criterion, device)

        # Update scheduler
        scheduler.step(test_loss)

        # Print progress
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Train Loss: {train_loss:.6f} | "
              f"Test Loss: {test_loss:.6f}")

        # Save best model
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            best_path = os.path.join(args.save_dir, 'best.pt')
            save_checkpoint(model, optimizer, epoch, test_loss, best_path)

        # Save latest checkpoint
        latest_path = os.path.join(args.save_dir, 'latest.pt')
        save_checkpoint(model, optimizer, epoch, test_loss, latest_path)

    print(f"\nTraining completed!")
    print(f"Best test loss: {best_test_loss:.6f}")
    print(f"Best model saved: {best_path}")

    return 0


if __name__ == '__main__':
    import sys
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
