# Configuration Guide
## LSTM Sine Wave Demixer

**Version:** 1.0
**Date:** 2025-11-12

---

## Table of Contents

1. [Overview](#1-overview)
2. [Configuration Files](#2-configuration-files)
3. [Environment Variables](#3-environment-variables)
4. [Configuration Loading](#4-configuration-loading)
5. [Configuration Sections](#5-configuration-sections)
6. [Examples](#6-examples)
7. [Best Practices](#7-best-practices)
8. [Troubleshooting](#8-troubleshooting)

---

## 1. Overview

The LSTM Sine Wave Demixer uses a flexible configuration system that supports:

- **YAML configuration files** for default settings and experiment configurations
- **Environment variables** for secrets, deployment-specific settings, and overrides
- **Command-line arguments** for quick parameter changes (existing CLI)

**Precedence Order (highest to lowest):**
1. Command-line arguments
2. Environment variables
3. YAML configuration file
4. Hard-coded defaults

### 1.1 Why Configuration Management?

**Benefits:**
- ✅ **Reproducibility:** Save exact configurations for experiments
- ✅ **Flexibility:** Easy parameter tuning without code changes
- ✅ **Security:** Keep secrets out of code and version control
- ✅ **Best Practices:** Industry-standard configuration management
- ✅ **Experimentation:** Quick A/B testing with different configs

---

## 2. Configuration Files

### 2.1 config/default.yaml

**Location:** `config/default.yaml`
**Purpose:** Default hyperparameters and settings for the project.

**Structure:**
```yaml
data:
  output_dir: "data/"
  sampling_rate: 1000
  duration: 10.0
  n_train: 40000
  n_test: 40000
  train_seed: 1
  test_seed: 2

model:
  input_dim: 5
  hidden_size: 32
  num_layers: 1
  output_dim: 1

training:
  epochs: 20
  batch_size: 256
  learning_rate: 0.001
  weight_decay: 0.00001
  seed: 42

evaluation:
  batch_size: 256
  n_plot_samples: 2000
  plots_dir: "plots/"
```

**Usage:**
```python
from src.config_loader import load_config

config = load_config()  # Loads config/default.yaml
batch_size = config['training']['batch_size']
```

### 2.2 Custom Configuration Files

Create custom configurations for experiments:

```bash
# Copy default config
cp config/default.yaml config/experiment_01.yaml

# Edit parameters
vim config/experiment_01.yaml

# Load custom config
CONFIG_PATH=config/experiment_01.yaml python src/train.py
```

**Example custom config (experiment_01.yaml):**
```yaml
# Override only what you need
training:
  epochs: 50
  batch_size: 512
  learning_rate: 0.0005

model:
  hidden_size: 64
```

---

## 3. Environment Variables

### 3.1 .env File

**Location:** `.env` (root directory)
**Purpose:** Store environment-specific settings and secrets.

⚠️ **Important:** `.env` is gitignored and should NEVER be committed!

**Setup:**
```bash
# Copy example file
cp .env.example .env

# Edit with your values
vim .env
```

### 3.2 Available Environment Variables

#### **Paths**

| Variable | Description | Example |
|----------|-------------|---------|
| `CONFIG_PATH` | Path to configuration file | `config/custom.yaml` |
| `DATA_DIR` | Data directory | `data/` |
| `CHECKPOINT_DIR` | Model checkpoint directory | `runs/` |
| `PLOTS_DIR` | Plots output directory | `plots/` |
| `LOGS_DIR` | Logs directory | `logs/` |

#### **Model Hyperparameters**

| Variable | Description | Default |
|----------|-------------|---------|
| `LSTM_HIDDEN_SIZE` | LSTM hidden state size | `32` |
| `BATCH_SIZE` | Training batch size | `256` |
| `LEARNING_RATE` | Learning rate | `0.001` |
| `NUM_EPOCHS` | Number of training epochs | `20` |

#### **Random Seeds**

| Variable | Description | Default |
|----------|-------------|---------|
| `SEED_GLOBAL` | Global random seed | `42` |
| `SEED_DATA_TRAIN` | Training data seed | `1` |
| `SEED_DATA_TEST` | Test data seed | `2` |

#### **Device Configuration**

| Variable | Description | Options |
|----------|-------------|---------|
| `DEVICE` | Device for training | `auto`, `cuda`, `cpu` |
| `CUDA_VISIBLE_DEVICES` | Visible CUDA devices | `0`, `0,1`, etc. |

#### **Logging**

| Variable | Description | Options |
|----------|-------------|---------|
| `LOG_LEVEL` | Logging verbosity | `DEBUG`, `INFO`, `WARNING`, `ERROR` |

### 3.3 Using Environment Variables

**Method 1: .env file (recommended)**
```bash
# Create .env file
echo "BATCH_SIZE=512" >> .env
echo "LEARNING_RATE=0.0005" >> .env

# Run training (automatically loads .env)
python src/train.py
```

**Method 2: Export in shell**
```bash
export BATCH_SIZE=512
export LEARNING_RATE=0.0005
python src/train.py
```

**Method 3: Inline with command**
```bash
BATCH_SIZE=512 LEARNING_RATE=0.0005 python src/train.py
```

---

## 4. Configuration Loading

### 4.1 Programmatic Usage

```python
from src.config_loader import load_config

# Load default configuration
config = load_config()

# Load custom configuration
config = load_config('config/experiment_01.yaml')

# Access configuration values
batch_size = config['training']['batch_size']
hidden_size = config['model']['hidden_size']
data_dir = config['paths']['data_dir']
```

### 4.2 Configuration Precedence Example

**Scenario:** You want batch_size=512 for one experiment

**Option 1: Modify config file**
```yaml
# config/experiment_01.yaml
training:
  batch_size: 512
```
```bash
CONFIG_PATH=config/experiment_01.yaml python src/train.py
```

**Option 2: Environment variable**
```bash
BATCH_SIZE=512 python src/train.py
```

**Option 3: Command-line argument (existing)**
```bash
python src/train.py --batch-size 512
```

**Precedence:** CLI > Environment Variable > Config File > Default

---

## 5. Configuration Sections

### 5.1 Data Configuration

Controls dataset generation parameters.

```yaml
data:
  output_dir: "data/"           # Where to save datasets
  sampling_rate: 1000           # Hz
  duration: 10.0                # Seconds
  n_train: 40000               # Training samples
  n_test: 40000                # Test samples
  train_seed: 1                 # Random seed for training data
  test_seed: 2                  # Random seed for test data
  frequencies: [1.0, 3.0, 5.0, 7.0]  # Base frequencies (Hz)
  noise:
    amplitude_min: 0.8          # Minimum amplitude multiplier
    amplitude_max: 1.2          # Maximum amplitude multiplier
    phase_min: 0                # Minimum phase (radians)
    phase_max: 6.283185307      # Maximum phase (2π radians)
```

### 5.2 Model Configuration

Defines LSTM architecture parameters.

```yaml
model:
  input_dim: 5                  # S[t] + 4 one-hot components
  hidden_size: 32               # LSTM hidden state size
  num_layers: 1                 # Number of LSTM layers
  output_dim: 1                 # Predicted sine value
  sequence_length: 1            # L=1 (independent samples)
```

### 5.3 Training Configuration

Controls training process and optimization.

```yaml
training:
  epochs: 20                    # Training epochs
  batch_size: 256               # Batch size
  learning_rate: 0.001          # Initial learning rate
  weight_decay: 0.00001         # L2 regularization
  seed: 42                      # Random seed for training
  checkpoint_dir: "runs/"       # Checkpoint save directory

  optimizer:
    name: "adam"                # Optimizer type
    betas: [0.9, 0.999]         # Adam beta parameters
    eps: 1.0e-08                # Adam epsilon

  scheduler:
    name: "reduce_on_plateau"   # LR scheduler type
    mode: "min"                 # Monitor minimum metric
    factor: 0.5                 # LR reduction factor
    patience: 5                 # Epochs to wait before reducing
    min_lr: 1.0e-06             # Minimum learning rate
```

### 5.4 Evaluation Configuration

Controls model evaluation and visualization.

```yaml
evaluation:
  batch_size: 256               # Evaluation batch size
  n_plot_samples: 2000          # Samples to visualize
  plots_dir: "plots/"           # Plot output directory

  plot:
    dpi: 150                    # Plot resolution
    figsize: [12, 8]            # Single plot size
    figsize_grid: [14, 10]      # Grid plot size
```

### 5.5 Device Configuration

Manages hardware device selection.

```yaml
device:
  preference: "auto"            # auto, cuda, or cpu

  cuda:
    deterministic: true         # Deterministic CUDA operations
    benchmark: false            # CUDA benchmark mode
```

### 5.6 Reproducibility Configuration

Ensures reproducible results.

```yaml
reproducibility:
  enabled: true                 # Enable deterministic mode

  seeds:
    global: 42                  # Global random seed
    data_train: 1               # Training data seed
    data_test: 2                # Test data seed
```

---

## 6. Examples

### 6.1 Example 1: Quick Experiment

**Goal:** Test with larger batch size and longer training

```bash
# Set environment variables
export BATCH_SIZE=512
export NUM_EPOCHS=50

# Run training
python src/train.py
```

### 6.2 Example 2: Custom Configuration

**Goal:** Create reusable experiment configuration

```yaml
# config/large_model.yaml
model:
  hidden_size: 64
  num_layers: 2

training:
  epochs: 50
  batch_size: 512
  learning_rate: 0.0005

experiment:
  name: "large-model-experiment"
  tags: ["large-model", "extended-training"]
```

```bash
CONFIG_PATH=config/large_model.yaml python src/train.py
```

### 6.3 Example 3: Development vs Production

**Development (.env.development):**
```bash
BATCH_SIZE=64
NUM_EPOCHS=5
LOG_LEVEL=DEBUG
DATA_DIR=data/dev/
```

**Production (.env.production):**
```bash
BATCH_SIZE=256
NUM_EPOCHS=20
LOG_LEVEL=INFO
DATA_DIR=data/prod/
```

```bash
# Development
cp .env.development .env
python src/train.py

# Production
cp .env.production .env
python src/train.py
```

### 6.4 Example 4: Hyperparameter Grid Search

```bash
# Script: grid_search.sh
for hidden in 16 32 64 128; do
  for lr in 0.001 0.0005 0.0001; do
    echo "Training with hidden=$hidden, lr=$lr"
    LSTM_HIDDEN_SIZE=$hidden LEARNING_RATE=$lr python src/train.py \
      --save-dir runs/grid_${hidden}_${lr}/
  done
done
```

---

## 7. Best Practices

### 7.1 Configuration Management

✅ **DO:**
- Keep `config/default.yaml` with sensible defaults
- Use `.env` for environment-specific settings
- Version control all `.yaml` config files
- Document configuration changes in experiment notes
- Use descriptive names for custom configs (e.g., `experiment_large_model.yaml`)

❌ **DON'T:**
- Commit `.env` files to version control
- Hard-code secrets or credentials
- Use absolute paths in config files
- Modify `default.yaml` for experiments (create new configs instead)

### 7.2 Security

⚠️ **Critical Security Rules:**

1. **NEVER commit secrets to Git:**
   ```bash
   # Always in .gitignore
   .env
   .env.*
   *.secret
   secrets/
   ```

2. **Use environment variables for secrets:**
   ```bash
   # Good: In .env (not committed)
   API_KEY=your_secret_key_here

   # Bad: In config.yaml (committed)
   api:
     key: your_secret_key_here  # WRONG!
   ```

3. **Validate .gitignore:**
   ```bash
   # Check that .env is ignored
   git check-ignore .env
   # Should output: .env
   ```

4. **Review before committing:**
   ```bash
   git diff config/
   # Ensure no secrets in config files
   ```

### 7.3 Reproducibility

Ensure experiments are reproducible:

```yaml
# Save exact configuration used
reproducibility:
  enabled: true
  seeds:
    global: 42
    data_train: 1
    data_test: 2

experiment:
  name: "experiment_01"
  run_name: "run_2025_11_12"
  notes: "Testing larger hidden size with extended training"
```

**Track everything:**
```bash
# Save configuration with results
python src/train.py
cp config/default.yaml runs/experiment_01/config_used.yaml
```

### 7.4 Organization

**Recommended directory structure:**
```
config/
├── default.yaml              # Default configuration
├── experiments/              # Experiment configurations
│   ├── baseline.yaml
│   ├── large_model.yaml
│   └── extended_training.yaml
├── production.yaml           # Production settings
└── development.yaml          # Development settings

.env                          # Local environment (not committed)
.env.example                  # Example environment file (committed)
```

---

## 8. Troubleshooting

### 8.1 Configuration Not Loading

**Problem:** Configuration file not found

```
FileNotFoundError: Configuration file not found: config/default.yaml
```

**Solutions:**
```bash
# Verify file exists
ls -la config/default.yaml

# Check current directory
pwd  # Should be project root

# Create config if missing
mkdir -p config
# Copy from template or create new
```

### 8.2 Environment Variables Not Working

**Problem:** Environment variables not being applied

**Solutions:**
```bash
# Ensure .env file exists
ls -la .env

# Check .env is loaded
python -c "from dotenv import load_dotenv; load_dotenv(); import os; print(os.getenv('BATCH_SIZE'))"

# Verify python-dotenv installed
pip install python-dotenv

# Check for typos in variable names
cat .env
```

### 8.3 Invalid YAML Syntax

**Problem:** YAML parsing error

```
yaml.YAMLError: mapping values are not allowed here
```

**Solutions:**
```bash
# Validate YAML syntax
python -c "import yaml; yaml.safe_load(open('config/default.yaml'))"

# Common issues:
# - Missing spaces after colons
# - Incorrect indentation (use spaces, not tabs)
# - Unquoted strings with special characters
```

### 8.4 Configuration Conflicts

**Problem:** Unexpected parameter values

**Debugging:**
```python
from src.config_loader import load_config, print_config

config = load_config()
print_config(config)  # Print entire configuration

# Check specific value
print(f"Batch size: {config['training']['batch_size']}")

# Check environment variables
import os
print(f"BATCH_SIZE env: {os.getenv('BATCH_SIZE')}")
```

### 8.5 Permission Issues

**Problem:** Cannot write to directory

```
PermissionError: [Errno 13] Permission denied: 'data/'
```

**Solutions:**
```bash
# Check directory permissions
ls -ld data/ runs/ plots/

# Fix permissions
chmod 755 data/ runs/ plots/

# Or use different directory
export DATA_DIR=/tmp/lstm-data/
```

---

## 9. Migration Guide

### 9.1 Updating Existing Scripts

**Before (hardcoded parameters):**
```python
batch_size = 256
learning_rate = 0.001
hidden_size = 32
```

**After (configuration-based):**
```python
from src.config_loader import load_config

config = load_config()
batch_size = config['training']['batch_size']
learning_rate = config['training']['learning_rate']
hidden_size = config['model']['hidden_size']
```

### 9.2 Backward Compatibility

The existing CLI arguments still work and take precedence:

```bash
# Still works as before
python src/train.py --batch-size 512 --epochs 50 --hidden 64

# Can combine with config file
CONFIG_PATH=config/custom.yaml python src/train.py --batch-size 512
# CLI argument (512) overrides config file value
```

---

## 10. Reference

### 10.1 Configuration Loader API

```python
from src.config_loader import (
    load_config,      # Load configuration
    get_env,          # Get environment variable
    merge_configs,    # Merge two configs
    save_config,      # Save config to file
    print_config      # Print config to console
)

# Load configuration
config = load_config()                    # Default
config = load_config('config/custom.yaml')  # Custom

# Get environment variable
value = get_env('KEY', 'default_value')

# Merge configurations
merged = merge_configs(base_config, override_config)

# Save configuration
save_config(config, 'config/saved.yaml')

# Print configuration
print_config(config)
```

### 10.2 Environment Variable Reference

See [.env.example](.env.example) for complete list of supported environment variables.

### 10.3 Configuration Schema

See [config/default.yaml](config/default.yaml) for complete configuration schema with comments.

---

## 11. Summary

### Key Points

✅ **Three-layer configuration system:**
1. YAML files for defaults and experiments
2. Environment variables for overrides and secrets
3. CLI arguments for quick changes

✅ **Security:**
- `.env` files gitignored
- No secrets in code or config files
- Environment variables for sensitive data

✅ **Flexibility:**
- Easy parameter tuning
- Multiple experiments with different configs
- Environment-specific settings

✅ **Reproducibility:**
- Save exact configurations
- Fixed random seeds
- Version control for config files

### Quick Start

```bash
# 1. Setup
cp .env.example .env
pip install -r requirements.txt

# 2. Use defaults
python src/train.py

# 3. Override with environment variables
BATCH_SIZE=512 NUM_EPOCHS=50 python src/train.py

# 4. Use custom configuration
CONFIG_PATH=config/experiment_01.yaml python src/train.py
```

---

**Document Version:** 1.0
**Last Updated:** 2025-11-12
**Status:** ✅ Complete
