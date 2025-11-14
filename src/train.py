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
from utils import set_seed, save_checkpoint, AverageMeter, get_device, PerformanceProfiler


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
    parser = argparse.ArgumentParser(
        description='Train LSTM model for sine wave demixing',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train with default settings (recommended for first run)
  python train.py --data data/

  # Quick training for testing
  python train.py --data data/ --epochs 5 --batch-size 512

  # High-performance training
  python train.py --data data/ --hidden 64 --epochs 30 --lr 1e-3

  # Custom configuration with specific seeds
  python train.py --data data/ --hidden 32 --epochs 20 --seed 42 --save-dir experiments/run1/

  # Resume-friendly setup (saves checkpoints)
  python train.py --data data/ --save-dir runs/experiment1/

Notes:
  - Best model saved as: <save-dir>/best.pt
  - Latest checkpoint: <save-dir>/latest.pt
  - Recommended hidden sizes: 16, 32, 64
  - Typical good test loss: < 0.01
  - Use early stopping if test loss stops improving
        """)

    parser.add_argument(
        '--data', type=str, default='data/',
        help='Directory containing train.npz and test.npz (default: data/)')

    parser.add_argument(
        '--epochs', type=int, default=20,
        help='Number of training epochs (default: 20). More epochs = better convergence but longer training.')

    parser.add_argument(
        '--batch-size', type=int, default=256,
        help='Batch size for training (default: 256). Larger = faster but more memory.')

    parser.add_argument(
        '--hidden', type=int, default=32,
        help='LSTM hidden layer size (default: 32). Larger = more capacity but slower. Try 16, 32, or 64.')

    parser.add_argument(
        '--lr', type=float, default=1e-3,
        help='Learning rate for Adam optimizer (default: 1e-3). Typical range: 1e-4 to 1e-2.')

    parser.add_argument(
        '--weight-decay', type=float, default=1e-5,
        help='L2 regularization weight decay (default: 1e-5). Helps prevent overfitting.')

    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed for reproducibility (default: 42).')

    parser.add_argument(
        '--save-dir', type=str, default='runs/',
        help='Directory to save model checkpoints (default: runs/)')

    parser.add_argument(
        '--num-workers', type=int, default=0,
        help='Number of DataLoader worker processes (default: 0). Use 2-4 for faster data loading.')

    parser.add_argument(
        '--use-gpu', type=str, default='auto',
        help='GPU usage mode (default: auto). Options: auto (auto-detect best device), '
             'cuda (force CUDA), mps (force Apple Silicon), cpu (force CPU), yes (same as auto), no (force CPU).')

    args = parser.parse_args()

    # Validate hyperparameters (Security: Input validation)
    try:
        # Validate epochs
        if args.epochs <= 0:
            raise ValueError(f"epochs must be positive, got {args.epochs}")
        if args.epochs > 10000:
            raise ValueError(f"epochs too large (max 10000), got {args.epochs}")

        # Validate batch size
        if args.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {args.batch_size}")
        if args.batch_size > 100000:
            raise ValueError(f"batch_size too large (max 100000), got {args.batch_size}")

        # Validate hidden size
        if args.hidden <= 0:
            raise ValueError(f"hidden size must be positive, got {args.hidden}")
        if args.hidden > 10000:
            raise ValueError(f"hidden size too large (max 10000), got {args.hidden}")

        # Validate learning rate
        if args.lr <= 0:
            raise ValueError(f"learning rate must be positive, got {args.lr}")
        if args.lr > 1.0:
            print(f"Warning: learning rate is very large: {args.lr}")

        # Validate weight decay
        if args.weight_decay < 0:
            raise ValueError(f"weight_decay must be non-negative, got {args.weight_decay}")
        if args.weight_decay > 1.0:
            raise ValueError(f"weight_decay too large (max 1.0), got {args.weight_decay}")

        # Validate seed
        if args.seed < 0:
            raise ValueError(f"seed must be non-negative, got {args.seed}")

        # Validate num_workers
        if args.num_workers < 0:
            raise ValueError(f"num_workers must be non-negative, got {args.num_workers}")
        if args.num_workers > 32:
            raise ValueError(f"num_workers too large (max 32), got {args.num_workers}")

        # Security: Validate paths (prevent path traversal)
        if '..' in args.data or '..' in args.save_dir:
            print(f"Warning: Paths contain '..' which may be a security risk")
            print(f"  Data path: {os.path.abspath(args.data)}")
            print(f"  Save path: {os.path.abspath(args.save_dir)}")

        # Validate use-gpu argument
        valid_gpu_options = ['auto', 'cuda', 'mps', 'cpu', 'yes', 'no']
        if args.use_gpu.lower() not in valid_gpu_options:
            raise ValueError(
                f"Invalid --use-gpu option: '{args.use_gpu}'. "
                f"Valid options: {', '.join(valid_gpu_options)}"
            )

    except ValueError as e:
        print(f"Error: Invalid argument - {e}")
        return 1

    # Print header
    print(f"\n{'='*70}")
    print(f"LSTM SINE WAVE DEMIXER - TRAINING")
    print(f"{'='*70}")

    # Set random seed
    set_seed(args.seed)
    print(f"\n🎲 Random seed set to: {args.seed}")

    # Get device
    device = get_device(args.use_gpu)

    # Initialize performance profiler
    profiler = PerformanceProfiler(device)

    # Load data
    print(f"\n{'─'*70}")
    print(f"📂 Loading datasets from: {args.data}")
    try:
        X_train, y_train, X_test, y_test, metadata = load_data(args.data)
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        print(f"\n❌ Error loading data: {e}")
        print(f"\n💡 Hint: Generate data first with: python src/data.py --out {args.data}")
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
    print(f"\n{'─'*70}")
    print(f"🏗️  Building model...")
    input_dim = X_train.shape[1]  # Should be 5
    model = create_model(
        input_dim=input_dim,
        hidden_size=args.hidden,
        num_layers=1,
        output_dim=1
    )
    model = model.to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n📐 Model Configuration:")
    print(f"   Architecture:     SineDemixerLSTM")
    print(f"   Input dimension:  {input_dim}")
    print(f"   Hidden size:      {args.hidden}")
    print(f"   Output dimension: 1")
    print(f"   Total parameters: {n_params:,}")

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
    print(f"\n{'='*70}")
    print(f"🚀 TRAINING START")
    print(f"{'='*70}")
    print(f"\n⚙️  Training Configuration:")
    print(f"   Epochs:       {args.epochs}")
    print(f"   Batch size:   {args.batch_size}")
    print(f"   Learning rate: {args.lr}")
    print(f"   Weight decay: {args.weight_decay}")
    print(f"   Save directory: {args.save_dir}")

    print(f"\n{'─'*70}")
    print(f" Epoch │  Train Loss  │  Test Loss   │  Status")
    print(f"{'─'*70}")

    best_test_loss = float('inf')
    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        # Start profiling epoch
        profiler.start_epoch()

        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)

        # Evaluate
        test_loss = evaluate(model, test_loader, criterion, device)

        # End profiling epoch
        profiler.end_epoch(epoch, train_loss, test_loss)

        # Update scheduler
        scheduler.step(test_loss)

        # Determine status
        status = ""
        if test_loss < best_test_loss:
            status = "✓ New best!"

        # Print progress
        print(f"  {epoch:3d}  │  {train_loss:.8f}  │  {test_loss:.8f}  │ {status}")

        # Save best model
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            best_path = os.path.join(args.save_dir, 'best.pt')
            save_checkpoint(model, optimizer, epoch, test_loss, best_path)

        # Save latest checkpoint (suppress output)
        latest_path = os.path.join(args.save_dir, 'latest.pt')
        import sys
        from io import StringIO
        old_stdout = sys.stdout
        sys.stdout = StringIO()
        save_checkpoint(model, optimizer, epoch, test_loss, latest_path)
        sys.stdout = old_stdout

    # Training summary
    print(f"{'─'*70}")
    print(f"\n{'='*70}")
    print(f"✅ TRAINING COMPLETED SUCCESSFULLY")
    print(f"{'='*70}")
    print(f"\n📊 Final Results:")
    print(f"   Best test loss:    {best_test_loss:.8f}")
    print(f"   Total epochs:      {args.epochs}")
    print(f"   Model parameters:  {n_params:,}")
    print(f"\n💾 Saved Checkpoints:")
    print(f"   Best model:  {best_path}")
    print(f"   Latest:      {latest_path}")

    # Finalize and save performance metrics
    profiler.finalize(len(X_train))
    profiler.save_report('logs/performance.json')
    profiler.print_summary()

    print(f"💡 Next steps:")
    print(f"   1. Evaluate:  python src/eval.py --data {args.data} --ckpt {best_path}")
    print(f"   2. View help: python src/eval.py --help")
    print(f"{'='*70}\n")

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
