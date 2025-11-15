# Error Handling Documentation

## Table of Contents

- [Overview](#overview)
- [Handled Error Cases](#handled-error-cases)
  - [1. Data Generation Errors (`src/data.py`)](#1-data-generation-errors-srcdatapy)
  - [2. Model Errors (`src/model.py`)](#2-model-errors-srcmodelpy)
  - [3. Checkpoint Errors (`src/utils.py`)](#3-checkpoint-errors-srcutilspy)
  - [4. Data Loading Errors (`src/train.py`, `src/eval.py`)](#4-data-loading-errors-srctrainpy-srcevalpy)
  - [5. Training Errors (`src/train.py`)](#5-training-errors-srctrainpy)
  - [6. Evaluation Errors (`src/eval.py`)](#6-evaluation-errors-srcevalpy)
  - [7. Utility Function Errors (`src/utils.py`)](#7-utility-function-errors-srcutilspy)
- [Error Categories Summary](#error-categories-summary)
- [Testing Error Handling](#testing-error-handling)
- [Best Practices](#best-practices)
- [Error Handling Checklist](#error-handling-checklist)
- [Recovery Procedures](#recovery-procedures)
  - [If Data Generation Fails](#if-data-generation-fails)
  - [If Training Fails](#if-training-fails)
  - [If Evaluation Fails](#if-evaluation-fails)
  - [If Checkpoint Loading Fails](#if-checkpoint-loading-fails)
- [Additional Resources](#additional-resources)

---

## Overview

This document describes the error handling mechanisms implemented in the LSTM Sine Wave Demixer project. The system includes comprehensive validation, graceful error handling, and clear error messages to help users diagnose and fix issues.

## Handled Error Cases

### 1. **Data Generation Errors** (`src/data.py`)

#### 1.1 Invalid Parameters

**Error Cases:**
- Negative or zero sampling rate
- Sampling rate too low (< 10 Hz)
- Negative or zero duration
- Duration too large (> 1000 s)
- Negative or zero number of signals
- Too many signals (> 1M, memory risk)
- Invalid data types (non-numeric fs/tmax, non-integer seed)

**How to Reproduce:**
```bash
# Invalid sampling rate
python src/data.py --fs -100
python src/data.py --fs 0
python src/data.py --fs 5

# Invalid duration
python src/data.py --tmax -10
python src/data.py --tmax 0
python src/data.py --tmax 2000

# Invalid number of samples
python src/data.py --n-train -1000
python src/data.py --n-train 0
```

**Expected Behavior:**
- Raises `ValueError` with descriptive message
- Program exits with code 1
- Clear error message printed to stderr

**Example Error Message:**
```
Error: Invalid argument - Sampling rate must be positive, got -100
```

#### 1.2 File System Errors

**Error Cases:**
- No write permission for output directory
- Disk full when saving dataset files
- Invalid output path

**How to Reproduce:**
```bash
# Permission denied (create read-only directory first)
chmod 444 data/
python src/data.py --out data/

# Disk full (simulate with quota or mount point)
# This is system-dependent and hard to reproduce safely
```

**Expected Behavior:**
- Catches `PermissionError` and `OSError`
- Prints clear error message
- Exits with code 1

**Example Error Message:**
```
Error: Permission denied to write files in: data/
Error: Failed to save dataset files (disk full?): [Errno 28] No space left on device
```

---

### 2. **Model Errors** (`src/model.py`)

#### 2.1 Invalid Architecture Parameters

**Error Cases:**
- Non-integer dimensions
- Negative or zero input_dim, hidden_size, num_layers, output_dim
- Invalid parameter types

**How to Reproduce:**
```python
from src.model import SineDemixerLSTM

# Invalid dimensions
model = SineDemixerLSTM(input_dim=-5)  # ValueError
model = SineDemixerLSTM(hidden_size=0)  # ValueError
model = SineDemixerLSTM(num_layers=-1)  # ValueError

# Invalid types
model = SineDemixerLSTM(input_dim="5")  # TypeError
model = SineDemixerLSTM(hidden_size=32.5)  # TypeError
```

**Expected Behavior:**
- Raises `ValueError` for invalid values
- Raises `TypeError` for invalid types
- Clear error message indicating the problem

**Example Error Message:**
```
ValueError: input_dim must be positive, got -5
TypeError: hidden_size must be an integer, got float
```

#### 2.2 Invalid Input Data

**Error Cases:**
- Wrong tensor dimensions (not 3D)
- Input dimension mismatch
- NaN or inf values in input
- Non-tensor input

**How to Reproduce:**
```python
import torch
from src.model import SineDemixerLSTM

model = SineDemixerLSTM(input_dim=5, hidden_size=32)

# Wrong dimensions
x = torch.randn(16, 5)  # 2D instead of 3D
output, hidden = model(x)  # ValueError

# Dimension mismatch
x = torch.randn(16, 1, 10)  # Wrong input_dim
output, hidden = model(x)  # ValueError

# NaN values
x = torch.randn(16, 1, 5)
x[0, 0, 0] = float('nan')
output, hidden = model(x)  # ValueError

# Infinite values
x = torch.randn(16, 1, 5)
x[0, 0, 0] = float('inf')
output, hidden = model(x)  # ValueError

# Non-tensor input
output, hidden = model([1, 2, 3])  # TypeError
```

**Expected Behavior:**
- Raises `ValueError` for shape/value issues
- Raises `TypeError` for non-tensor input
- Clear error message

**Example Error Messages:**
```
ValueError: Input must be 3D (batch, seq_len, input_dim), got shape torch.Size([16, 5])
ValueError: Input dimension mismatch: expected 5, got 10
ValueError: Input contains NaN values
ValueError: Input contains infinite values
TypeError: Input must be a torch.Tensor, got list
```

---

### 3. **Checkpoint Errors** (`src/utils.py`)

#### 3.1 Missing Checkpoint Files

**Error Case:**
- Checkpoint file doesn't exist

**How to Reproduce:**
```bash
python src/eval.py --data data/ --ckpt nonexistent.pt
```

**Expected Behavior:**
- Raises `FileNotFoundError`
- Clear error message with file path

**Example Error Message:**
```
Error loading checkpoint: Checkpoint not found: nonexistent.pt
```

#### 3.2 Corrupted Checkpoints

**Error Cases:**
- File is not a valid PyTorch checkpoint
- Checkpoint is corrupted (incomplete write)
- Missing required keys ('model_state_dict')
- Architecture mismatch

**How to Reproduce:**
```bash
# Create corrupted checkpoint
echo "corrupted data" > runs/corrupted.pt
python src/eval.py --data data/ --ckpt runs/corrupted.pt

# Create checkpoint with wrong format
python -c "import torch; torch.save('not a dict', 'runs/wrong_format.pt')"
python src/eval.py --data data/ --ckpt runs/wrong_format.pt

# Create checkpoint missing model_state_dict
python -c "import torch; torch.save({'epoch': 1}, 'runs/missing_key.pt')"
python src/eval.py --data data/ --ckpt runs/missing_key.pt
```

**Expected Behavior:**
- Catches various exceptions
- Raises `RuntimeError` with descriptive message
- Suggests possible causes (corruption, architecture mismatch)

**Example Error Messages:**
```
Error loading checkpoint: Failed to load checkpoint (corrupted file?): ...
Error loading checkpoint: Invalid checkpoint format: expected dict, got str
Error loading checkpoint: Checkpoint missing 'model_state_dict' key
Error loading checkpoint: Failed to load model state (architecture mismatch?): ...
```

#### 3.3 Checkpoint Save Errors

**Error Cases:**
- No write permission
- Disk full
- Invalid path

**How to Reproduce:**
```bash
# Permission denied
mkdir -p runs/
chmod 444 runs/
python src/train.py --data data/ --save-dir runs/test/

# Invalid path (system-dependent)
python src/train.py --data data/ --save-dir /invalid/path/
```

**Expected Behavior:**
- Catches `PermissionError` and `OSError`
- Clear error message
- Training fails gracefully

**Example Error Messages:**
```
PermissionError: Permission denied to create directory: runs/test
OSError: Failed to save checkpoint (disk full?): ...
```

---

### 4. **Data Loading Errors** (`src/train.py`, `src/eval.py`)

#### 4.1 Missing Data Files

**Error Case:**
- Dataset files don't exist

**How to Reproduce:**
```bash
# Run training without generating data first
rm -rf data/
python src/train.py --data data/

# Run evaluation with wrong path
python src/eval.py --data wrong_path/ --ckpt runs/best.pt
```

**Expected Behavior:**
- Raises `FileNotFoundError`
- Helpful message telling user to run data generation

**Example Error Message:**
```
Error loading data: Dataset files not found. Please run data.py first.
Expected: data/train.npz, data/test.npz
```

#### 4.2 Corrupted Dataset Files

**Error Cases:**
- File is not valid NPZ format
- Missing required keys ('X' or 'y')
- Invalid array shapes
- Empty datasets

**How to Reproduce:**
```bash
# Corrupted file
echo "corrupted" > data/train.npz
python src/train.py --data data/

# Missing keys
python -c "import numpy as np; np.savez('data/train.npz', wrong_key=[1,2,3])"
python src/train.py --data data/

# Wrong shapes (manual creation with mismatched shapes)
python -c "import numpy as np; np.savez('data/train.npz', X=np.zeros((100,5)), y=np.zeros((50,)))"
python src/train.py --data data/

# Empty dataset
python -c "import numpy as np; np.savez('data/train.npz', X=np.zeros((0,5)), y=np.zeros((0,)))"
python src/train.py --data data/
```

**Expected Behavior:**
- Catches format errors
- Validates data structure
- Clear error messages

**Example Error Messages:**
```
Error loading data: Failed to load dataset files (corrupted?): ...
Error loading data: Training data missing 'X' or 'y' keys
Error loading data: Train data size mismatch: X=100, y=50
Error loading data: Dataset is empty
```

---

### 5. **Training Errors** (`src/train.py`)

#### 5.1 Invalid Hyperparameters

**Error Cases:**
- Negative or zero epochs, batch_size, hidden_size, learning_rate
- Very large learning rate (warning)

**How to Reproduce:**
```bash
python src/train.py --data data/ --epochs -10
python src/train.py --data data/ --batch-size 0
python src/train.py --data data/ --hidden -32
python src/train.py --data data/ --lr -0.001
python src/train.py --data data/ --lr 0
python src/train.py --data data/ --lr 10.0  # Warning
```

**Expected Behavior:**
- Validates all hyperparameters before training
- Exits with error code 1
- Warns for suspicious but valid values

**Example Error Messages:**
```
Error: epochs must be positive, got -10
Error: batch_size must be positive, got 0
Error: hidden size must be positive, got -32
Error: learning rate must be positive, got -0.001
Warning: learning rate is very large: 10.0
```

#### 5.2 Keyboard Interrupt

**Error Case:**
- User presses Ctrl+C during training

**How to Reproduce:**
```bash
python src/train.py --data data/ --epochs 100
# Press Ctrl+C during training
```

**Expected Behavior:**
- Catches `KeyboardInterrupt`
- Prints friendly message
- Exits cleanly with code 1

**Example Message:**
```
Training interrupted by user
```

---

### 6. **Evaluation Errors** (`src/eval.py`)

#### 6.1 Invalid Split Parameter

**Error Case:**
- split parameter is not 'train' or 'test'

**How to Reproduce:**
```python
from src.eval import load_data
X, y, metadata = load_data('data/', split='validation')  # ValueError
```

**Expected Behavior:**
- Raises `ValueError`
- Clear message about valid options

**Example Error Message:**
```
ValueError: split must be 'train' or 'test', got 'validation'
```

#### 6.2 Plot Directory Errors

**Error Cases:**
- No permission to create plots directory
- Disk full when saving plots

**How to Reproduce:**
```bash
# Permission denied
chmod 000 .
python src/eval.py --data data/ --ckpt runs/best.pt --plots-dir plots/
chmod 755 .  # Restore permissions

# Invalid path
python src/eval.py --data data/ --ckpt runs/best.pt --plots-dir /root/plots/
```

**Expected Behavior:**
- Catches permission and I/O errors
- Clear error message
- Exits with code 1

**Example Error Messages:**
```
Error: Permission denied to create directory: plots/
Error: Failed to create plots directory: ...
```

---

### 7. **Utility Function Errors** (`src/utils.py`)

#### 7.1 AverageMeter Invalid Values

**Error Cases:**
- Non-numeric value
- NaN or inf values
- Negative count parameter

**How to Reproduce:**
```python
from src.utils import AverageMeter

meter = AverageMeter()

# Invalid types
meter.update("0.5")  # TypeError
meter.update(0.5, n="1")  # TypeError

# Invalid values
meter.update(float('nan'))  # ValueError
meter.update(float('inf'))  # ValueError
meter.update(0.5, n=-1)  # ValueError
meter.update(0.5, n=0)  # ValueError
```

**Expected Behavior:**
- Raises `TypeError` for invalid types
- Raises `ValueError` for invalid values
- Clear error messages

**Example Error Messages:**
```
TypeError: val must be numeric, got str
TypeError: n must be an integer, got str
ValueError: val is NaN
ValueError: val is infinite
ValueError: n must be positive, got -1
```

---

## Error Categories Summary

| Category | Error Types | Modules Affected |
|----------|-------------|------------------|
| **File System** | Missing files, permission denied, disk full | `data.py`, `train.py`, `eval.py`, `utils.py` |
| **Invalid Parameters** | Wrong types, out-of-range values, negative values | All modules |
| **Data Corruption** | Corrupted checkpoints, corrupted datasets | `train.py`, `eval.py`, `utils.py` |
| **Invalid Shapes** | Dimension mismatches, wrong tensor shapes | `model.py`, `train.py`, `eval.py` |
| **Invalid Values** | NaN, inf, unexpected data types | `model.py`, `utils.py` |
| **Architecture Mismatch** | Loading checkpoint with wrong model | `utils.py`, `eval.py` |

---

## Testing Error Handling

All error cases can be tested using the test suite:

```bash
# Run all error handling tests
pytest tests/test_errors.py -v

# Run specific error test category
pytest tests/test_errors.py::TestDataErrors -v
pytest tests/test_errors.py::TestModelErrors -v
pytest tests/test_errors.py::TestCheckpointErrors -v
```

See `tests/test_errors.py` for comprehensive test coverage of all error cases.

---

## Best Practices

### 1. **Always Validate Input**
All public functions validate their inputs before processing.

### 2. **Fail Fast**
Invalid parameters are caught immediately, before expensive operations.

### 3. **Clear Error Messages**
Error messages include:
- What went wrong
- What was expected
- What was received
- Suggestions for fixing (when applicable)

### 4. **Graceful Degradation**
Non-critical errors (e.g., metadata loading) issue warnings but don't stop execution.

### 5. **Exit Codes**
- `0`: Success
- `1`: Error occurred
- Programs handle exceptions and exit cleanly

### 6. **User-Friendly Messages**
Error messages are written for end users, not just developers.

---

## Error Handling Checklist

When adding new functionality, ensure:

- [ ] All inputs are validated
- [ ] File operations have try-except blocks
- [ ] Type checking for critical parameters
- [ ] Range checking for numeric parameters
- [ ] NaN/inf checking for floating point values
- [ ] Shape validation for tensors/arrays
- [ ] File existence checks
- [ ] Permission checks for I/O operations
- [ ] Clear error messages with context
- [ ] Appropriate exception types
- [ ] Tests for error cases
- [ ] Documentation of error behavior

---

## Recovery Procedures

### If Data Generation Fails:
1. Check disk space: `df -h`
2. Check permissions: `ls -la data/`
3. Verify parameters are valid
4. Try with smaller dataset first

### If Training Fails:
1. Verify data files exist: `ls data/`
2. Check hyperparameters are reasonable
3. Ensure sufficient disk space for checkpoints
4. Check CUDA availability if using GPU

### If Evaluation Fails:
1. Verify checkpoint file exists: `ls runs/`
2. Check checkpoint was saved completely
3. Ensure model architecture matches
4. Verify data files are valid

### If Checkpoint Loading Fails:
1. Check file exists and is readable
2. Verify file is not corrupted: `file runs/best.pt`
3. Try loading with Python to see detailed error:
   ```python
   import torch
   ckpt = torch.load('runs/best.pt')
   print(ckpt.keys())
   ```
4. Ensure model architecture matches training configuration

---

## Additional Resources

- See `tests/test_errors.py` for examples of all error cases
- See individual module docstrings for detailed error documentation
- See `docs/testing.md` for information about test coverage
