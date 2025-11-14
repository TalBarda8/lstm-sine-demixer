"""
Security tests for LSTM Sine Wave Demixer.

Tests input validation, security controls, and vulnerability prevention.
"""

import pytest
import sys
import os
import tempfile
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))


class TestInputValidation:
    """Test input validation in CLI scripts."""

    def test_negative_epochs_rejected(self, capsys):
        """Test that negative epochs are rejected in training."""
        # Import here to avoid module-level imports
        from train import main as train_main

        # Mock sys.argv
        original_argv = sys.argv
        try:
            sys.argv = ['train.py', '--data', 'data/', '--epochs', '-10']
            result = train_main()
            assert result == 1, "Should reject negative epochs"

            captured = capsys.readouterr()
            assert "Invalid argument" in captured.out
            assert "epochs must be positive" in captured.out
        finally:
            sys.argv = original_argv

    def test_excessive_epochs_rejected(self, capsys):
        """Test that excessive epochs are rejected."""
        from train import main as train_main

        original_argv = sys.argv
        try:
            sys.argv = ['train.py', '--data', 'data/', '--epochs', '999999']
            result = train_main()
            assert result == 1, "Should reject excessive epochs"

            captured = capsys.readouterr()
            assert "Invalid argument" in captured.out
            assert "epochs too large" in captured.out
        finally:
            sys.argv = original_argv

    def test_negative_batch_size_rejected(self, capsys):
        """Test that negative batch size is rejected."""
        from train import main as train_main

        original_argv = sys.argv
        try:
            sys.argv = ['train.py', '--data', 'data/', '--batch-size', '-256']
            result = train_main()
            assert result == 1, "Should reject negative batch size"

            captured = capsys.readouterr()
            assert "Invalid argument" in captured.out
            assert "batch_size must be positive" in captured.out
        finally:
            sys.argv = original_argv

    def test_negative_hidden_size_rejected(self, capsys):
        """Test that negative hidden size is rejected."""
        from train import main as train_main

        original_argv = sys.argv
        try:
            sys.argv = ['train.py', '--data', 'data/', '--hidden', '-32']
            result = train_main()
            assert result == 1, "Should reject negative hidden size"

            captured = capsys.readouterr()
            assert "Invalid argument" in captured.out
            assert "hidden size must be positive" in captured.out
        finally:
            sys.argv = original_argv

    def test_excessive_hidden_size_rejected(self, capsys):
        """Test that excessive hidden size is rejected."""
        from train import main as train_main

        original_argv = sys.argv
        try:
            sys.argv = ['train.py', '--data', 'data/', '--hidden', '999999']
            result = train_main()
            assert result == 1, "Should reject excessive hidden size"

            captured = capsys.readouterr()
            assert "Invalid argument" in captured.out
            assert "hidden size too large" in captured.out
        finally:
            sys.argv = original_argv

    def test_negative_learning_rate_rejected(self, capsys):
        """Test that negative learning rate is rejected."""
        from train import main as train_main

        original_argv = sys.argv
        try:
            sys.argv = ['train.py', '--data', 'data/', '--lr', '-0.001']
            result = train_main()
            assert result == 1, "Should reject negative learning rate"

            captured = capsys.readouterr()
            assert "Invalid argument" in captured.out
            assert "learning rate must be positive" in captured.out
        finally:
            sys.argv = original_argv

    def test_negative_weight_decay_rejected(self, capsys):
        """Test that negative weight decay is rejected."""
        from train import main as train_main

        original_argv = sys.argv
        try:
            sys.argv = ['train.py', '--data', 'data/', '--weight-decay', '-0.0001']
            result = train_main()
            assert result == 1, "Should reject negative weight decay"

            captured = capsys.readouterr()
            assert "Invalid argument" in captured.out
            assert "weight_decay must be non-negative" in captured.out
        finally:
            sys.argv = original_argv

    def test_excessive_weight_decay_rejected(self, capsys):
        """Test that excessive weight decay is rejected."""
        from train import main as train_main

        original_argv = sys.argv
        try:
            sys.argv = ['train.py', '--data', 'data/', '--weight-decay', '10.0']
            result = train_main()
            assert result == 1, "Should reject excessive weight decay"

            captured = capsys.readouterr()
            assert "Invalid argument" in captured.out
            assert "weight_decay too large" in captured.out
        finally:
            sys.argv = original_argv

    def test_negative_seed_rejected(self, capsys):
        """Test that negative seed is rejected."""
        from train import main as train_main

        original_argv = sys.argv
        try:
            sys.argv = ['train.py', '--data', 'data/', '--seed', '-42']
            result = train_main()
            assert result == 1, "Should reject negative seed"

            captured = capsys.readouterr()
            assert "Invalid argument" in captured.out
            assert "seed must be non-negative" in captured.out
        finally:
            sys.argv = original_argv

    def test_negative_num_workers_rejected(self, capsys):
        """Test that negative num_workers is rejected."""
        from train import main as train_main

        original_argv = sys.argv
        try:
            sys.argv = ['train.py', '--data', 'data/', '--num-workers', '-4']
            result = train_main()
            assert result == 1, "Should reject negative num_workers"

            captured = capsys.readouterr()
            assert "Invalid argument" in captured.out
            assert "num_workers must be non-negative" in captured.out
        finally:
            sys.argv = original_argv

    def test_excessive_num_workers_rejected(self, capsys):
        """Test that excessive num_workers is rejected."""
        from train import main as train_main

        original_argv = sys.argv
        try:
            sys.argv = ['train.py', '--data', 'data/', '--num-workers', '999']
            result = train_main()
            assert result == 1, "Should reject excessive num_workers"

            captured = capsys.readouterr()
            assert "Invalid argument" in captured.out
            assert "num_workers too large" in captured.out
        finally:
            sys.argv = original_argv

    def test_invalid_gpu_option_rejected(self, capsys):
        """Test that invalid GPU option is rejected."""
        from train import main as train_main

        original_argv = sys.argv
        try:
            sys.argv = ['train.py', '--data', 'data/', '--use-gpu', 'invalid']
            result = train_main()
            assert result == 1, "Should reject invalid GPU option"

            captured = capsys.readouterr()
            assert "Invalid argument" in captured.out
            assert "Invalid --use-gpu option" in captured.out
        finally:
            sys.argv = original_argv


class TestDataValidation:
    """Test input validation in data generation script."""

    def test_negative_sampling_rate_rejected(self, capsys):
        """Test that negative sampling rate is rejected."""
        from data import main as data_main

        original_argv = sys.argv
        try:
            sys.argv = ['data.py', '--out', 'test_data/', '--fs', '-1000']
            result = data_main()
            assert result == 1, "Should reject negative sampling rate"

            captured = capsys.readouterr()
            assert "Invalid argument" in captured.out
            assert "Sampling rate must be positive" in captured.out
        finally:
            sys.argv = original_argv

    def test_excessive_sampling_rate_rejected(self, capsys):
        """Test that excessive sampling rate is rejected."""
        from data import main as data_main

        original_argv = sys.argv
        try:
            sys.argv = ['data.py', '--out', 'test_data/', '--fs', '9999999']
            result = data_main()
            assert result == 1, "Should reject excessive sampling rate"

            captured = capsys.readouterr()
            assert "Invalid argument" in captured.out
            assert "Sampling rate too high" in captured.out
        finally:
            sys.argv = original_argv

    def test_negative_duration_rejected(self, capsys):
        """Test that negative duration is rejected."""
        from data import main as data_main

        original_argv = sys.argv
        try:
            sys.argv = ['data.py', '--out', 'test_data/', '--tmax', '-10.0']
            result = data_main()
            assert result == 1, "Should reject negative duration"

            captured = capsys.readouterr()
            assert "Invalid argument" in captured.out
            assert "Duration must be positive" in captured.out
        finally:
            sys.argv = original_argv

    def test_excessive_duration_rejected(self, capsys):
        """Test that excessive duration is rejected."""
        from data import main as data_main

        original_argv = sys.argv
        try:
            sys.argv = ['data.py', '--out', 'test_data/', '--tmax', '99999.0']
            result = data_main()
            assert result == 1, "Should reject excessive duration"

            captured = capsys.readouterr()
            assert "Invalid argument" in captured.out
            assert "Duration too long" in captured.out
        finally:
            sys.argv = original_argv

    def test_negative_train_samples_rejected(self, capsys):
        """Test that negative train samples is rejected."""
        from data import main as data_main

        original_argv = sys.argv
        try:
            sys.argv = ['data.py', '--out', 'test_data/', '--n-train', '-1000']
            result = data_main()
            assert result == 1, "Should reject negative train samples"

            captured = capsys.readouterr()
            assert "Invalid argument" in captured.out
            assert "training samples must be positive" in captured.out
        finally:
            sys.argv = original_argv

    def test_excessive_train_samples_rejected(self, capsys):
        """Test that excessive train samples is rejected."""
        from data import main as data_main

        original_argv = sys.argv
        try:
            sys.argv = ['data.py', '--out', 'test_data/', '--n-train', '99999999']
            result = data_main()
            assert result == 1, "Should reject excessive train samples"

            captured = capsys.readouterr()
            assert "Invalid argument" in captured.out
            assert "Too many training samples" in captured.out
        finally:
            sys.argv = original_argv

    def test_negative_seed_rejected(self, capsys):
        """Test that negative seed is rejected."""
        from data import main as data_main

        original_argv = sys.argv
        try:
            sys.argv = ['data.py', '--out', 'test_data/', '--train-seed', '-42']
            result = data_main()
            assert result == 1, "Should reject negative seed"

            captured = capsys.readouterr()
            assert "Invalid argument" in captured.out
            assert "seed must be non-negative" in captured.out
        finally:
            sys.argv = original_argv


class TestEvalValidation:
    """Test input validation in evaluation script."""

    def test_negative_hidden_size_rejected(self, capsys):
        """Test that negative hidden size is rejected in eval."""
        from eval import main as eval_main

        original_argv = sys.argv
        try:
            sys.argv = ['eval.py', '--data', 'data/', '--ckpt', 'runs/best.pt', '--hidden', '-32']
            result = eval_main()
            assert result == 1, "Should reject negative hidden size"

            captured = capsys.readouterr()
            assert "Invalid argument" in captured.out
            assert "hidden size must be positive" in captured.out
        finally:
            sys.argv = original_argv

    def test_excessive_hidden_size_rejected(self, capsys):
        """Test that excessive hidden size is rejected in eval."""
        from eval import main as eval_main

        original_argv = sys.argv
        try:
            sys.argv = ['eval.py', '--data', 'data/', '--ckpt', 'runs/best.pt', '--hidden', '999999']
            result = eval_main()
            assert result == 1, "Should reject excessive hidden size"

            captured = capsys.readouterr()
            assert "Invalid argument" in captured.out
            assert "hidden size too large" in captured.out
        finally:
            sys.argv = original_argv

    def test_negative_plot_samples_rejected(self, capsys):
        """Test that negative plot samples is rejected."""
        from eval import main as eval_main

        original_argv = sys.argv
        try:
            sys.argv = ['eval.py', '--data', 'data/', '--ckpt', 'runs/best.pt', '--n-plot-samples', '-2000']
            result = eval_main()
            assert result == 1, "Should reject negative plot samples"

            captured = capsys.readouterr()
            assert "Invalid argument" in captured.out
            assert "n_plot_samples must be positive" in captured.out
        finally:
            sys.argv = original_argv

    def test_excessive_plot_samples_rejected(self, capsys):
        """Test that excessive plot samples is rejected."""
        from eval import main as eval_main

        original_argv = sys.argv
        try:
            sys.argv = ['eval.py', '--data', 'data/', '--ckpt', 'runs/best.pt', '--n-plot-samples', '99999999']
            result = eval_main()
            assert result == 1, "Should reject excessive plot samples"

            captured = capsys.readouterr()
            assert "Invalid argument" in captured.out
            assert "n_plot_samples too large" in captured.out
        finally:
            sys.argv = original_argv

    def test_nonexistent_checkpoint_rejected(self, capsys):
        """Test that nonexistent checkpoint is rejected."""
        from eval import main as eval_main

        original_argv = sys.argv
        try:
            sys.argv = ['eval.py', '--data', 'data/', '--ckpt', 'nonexistent_file.pt']
            result = eval_main()
            assert result == 1, "Should reject nonexistent checkpoint"

            captured = capsys.readouterr()
            assert "Invalid argument" in captured.out
            assert "Checkpoint file not found" in captured.out
        finally:
            sys.argv = original_argv

    def test_invalid_split_rejected(self, capsys):
        """Test that invalid split option is rejected."""
        from eval import main as eval_main

        original_argv = sys.argv
        try:
            sys.argv = ['eval.py', '--data', 'data/', '--ckpt', 'runs/best.pt', '--split', 'invalid']
            result = eval_main()
            assert result == 1, "Should reject invalid split"

            captured = capsys.readouterr()
            assert "Invalid argument" in captured.out
            assert "split must be 'train' or 'test'" in captured.out
        finally:
            sys.argv = original_argv

    def test_invalid_gpu_option_rejected(self, capsys):
        """Test that invalid GPU option is rejected in eval."""
        from eval import main as eval_main

        original_argv = sys.argv
        try:
            sys.argv = ['eval.py', '--data', 'data/', '--ckpt', 'runs/best.pt', '--use-gpu', 'invalid']
            result = eval_main()
            assert result == 1, "Should reject invalid GPU option"

            captured = capsys.readouterr()
            assert "Invalid argument" in captured.out
            assert "Invalid --use-gpu option" in captured.out
        finally:
            sys.argv = original_argv


class TestSecurityScanner:
    """Test security scanner functionality."""

    def test_security_scanner_imports(self):
        """Test that security_check module can be imported."""
        import security_check
        assert hasattr(security_check, 'SecurityScanner')
        assert hasattr(security_check, 'main')

    def test_security_scanner_initialization(self):
        """Test that SecurityScanner can be initialized."""
        import security_check
        scanner = security_check.SecurityScanner(verbose=False)
        assert scanner is not None
        assert scanner.verbose == False
        assert scanner.issues == []
        assert scanner.warnings == []

    def test_security_scanner_verbose_mode(self):
        """Test that SecurityScanner verbose mode works."""
        import security_check
        scanner = security_check.SecurityScanner(verbose=True)
        assert scanner.verbose == True


class TestGitignore:
    """Test .gitignore contains necessary patterns."""

    def test_gitignore_exists(self):
        """Test that .gitignore file exists."""
        gitignore_path = Path(__file__).parent.parent / '.gitignore'
        assert gitignore_path.exists(), ".gitignore file should exist"

    def test_gitignore_has_env_patterns(self):
        """Test that .gitignore includes environment variable patterns."""
        gitignore_path = Path(__file__).parent.parent / '.gitignore'
        with open(gitignore_path, 'r') as f:
            content = f.read()

        # Check for common patterns
        assert '.env' in content, ".gitignore should include .env"
        assert '*.env' in content, ".gitignore should include *.env"

    def test_gitignore_has_key_patterns(self):
        """Test that .gitignore includes key/credential patterns."""
        gitignore_path = Path(__file__).parent.parent / '.gitignore'
        with open(gitignore_path, 'r') as f:
            content = f.read()

        # Check for key patterns
        assert '*.key' in content, ".gitignore should include *.key"
        assert '*.pem' in content, ".gitignore should include *.pem"

    def test_gitignore_has_secret_patterns(self):
        """Test that .gitignore includes secret patterns."""
        gitignore_path = Path(__file__).parent.parent / '.gitignore'
        with open(gitignore_path, 'r') as f:
            content = f.read()

        # Check for secret patterns
        assert '*.secret' in content or 'secrets' in content, \
            ".gitignore should include secret patterns"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
