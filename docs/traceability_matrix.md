# Traceability Matrix

## Overview

This document maps each assignment requirement and submission guideline to specific files, tests, commands, and evidence that demonstrate compliance.

**Last Updated:** 2024-11-14
**Project:** LSTM Sine Wave Demixer
**Version:** 1.0

---

## Table of Contents

1. [Assignment Requirements](#assignment-requirements)
2. [Submission Guidelines](#submission-guidelines)
3. [ISO 25010 Quality Characteristics](#iso-25010-quality-characteristics)
4. [How to Verify](#how-to-verify)

---

## Assignment Requirements

### Requirement 1: Dataset Generation

**Requirement:**
> Mixed noisy signal S(t) as the average of 4 sinusoids with random amplitude ∼ U(0.8,1.2) and phase ∼ U(0,2π), with base frequencies f = {1,3,5,7} Hz; also create clean targets Targetᵢ(t) = sin(2π fᵢ t).

| Evidence Type | Location | Description |
|---------------|----------|-------------|
| **Implementation** | `src/data.py:30-90` | `SineWaveDataset.generate_signal()` method |
| **Formula** | `src/data.py:39-44` | Amplitude: `np.random.uniform(0.8, 1.2, len(freqs))`<br>Phase: `np.random.uniform(0, 2*np.pi, len(freqs))` |
| **Frequencies** | `src/data.py:268` | `freqs = [1.0, 3.0, 5.0, 7.0]` (fixed) |
| **Mixed Signal** | `src/data.py:49-52` | `S = np.mean([amp * sin(2π*f*t + phase)], axis=0)` |
| **Clean Targets** | `src/data.py:58-62` | `targets[i] = sin(2π*f*t)` (no noise) |
| **Tests** | `tests/test_data.py:10-50` | `test_generate_signal_shape()`, `test_signal_properties()` |
| **Verification** | Run: `python3 src/data.py --out data/` | Generates `data/train.npz`, `data/test.npz`, `data/metadata.npz` |

**Evidence:**
```bash
python3 src/data.py --out data/ --fs 1000 --tmax 10.0
# Output: train.npz (40k samples), test.npz (40k samples)
# Metadata confirms: fs=1000, freqs=[1, 3, 5, 7]
```

---

### Requirement 2: Train/Test Split

**Requirement:**
> Different seeds for train (seed #1) vs. test (seed #2).

| Evidence Type | Location | Description |
|---------------|----------|-------------|
| **Implementation** | `src/data.py:217-223` | `--train-seed` (default=1), `--test-seed` (default=2) |
| **Seed Usage** | `src/data.py:280-288` | Different seeds passed to `generate_dataset()` |
| **Reproducibility** | `src/utils.py:25-42` | `set_seed()` ensures deterministic generation |
| **Tests** | `tests/test_data.py:60-80` | `test_reproducibility()` verifies seeds work |
| **Metadata** | `data/metadata.npz` | Stores `train_seed=1`, `test_seed=2` |
| **Verification** | Run: `python3 src/data.py --train-seed 1 --test-seed 2` | Different random patterns in train vs test |

**Evidence:**
```bash
# Generate with explicit seeds
python3 src/data.py --out data/ --train-seed 1 --test-seed 2

# Verify metadata
python3 -c "import numpy as np; m=np.load('data/metadata.npz'); print(f\"Train seed: {m['train_seed']}, Test seed: {m['test_seed']}\")"
# Output: Train seed: 1, Test seed: 2
```

---

### Requirement 3: Model I/O Format

**Requirement:**
> Input is [S[t], one-hot C]; output is the clean sinus for the selected frequency.

| Evidence Type | Location | Description |
|---------------|----------|-------------|
| **Input Format** | `src/data.py:110-125` | `X = [S[t], C₀, C₁, C₂, C₃]` (5 dimensions) |
| **One-Hot Encoding** | `src/data.py:119` | `X[t, 1+i] = 1` for selected frequency i |
| **Output Format** | `src/data.py:122` | `y[t] = sin(2π*fᵢ*t)` (scalar) |
| **Model Architecture** | `src/model.py:20-45` | Input: (batch, 1, 5), Output: (batch, 1, 1) |
| **Tests** | `tests/test_data.py:100-120` | `test_one_hot_encoding()` |
| **Tests** | `tests/test_model.py:30-50` | `test_model_output_shape()` |
| **Verification** | Run: `pytest tests/test_data.py::test_one_hot_encoding -v` | Confirms one-hot format |

**Evidence:**
```bash
# Check data shape
python3 -c "import numpy as np; d=np.load('data/train.npz'); print(f\"X shape: {d['X'].shape}, y shape: {d['y'].shape}\")"
# Output: X shape: (40000, 5), y shape: (40000,)

# Verify one-hot encoding
python3 -c "import numpy as np; d=np.load('data/train.npz'); X=d['X']; print(f\"One-hot sum: {X[:,1:].sum(axis=1).mean()}\")"
# Output: One-hot sum: 1.0 (each sample has exactly one frequency selected)
```

---

### Requirement 4: Training Rule (L=1 with State Reset)

**Requirement:**
> Sequence length L = 1 with hidden state reset between samples (no temporal leakage).

| Evidence Type | Location | Description |
|---------------|----------|-------------|
| **Sequence Length** | `src/train.py:119` | `x = x.unsqueeze(1)` → (batch, seq_len=1, input_dim) |
| **State Reset** | `src/train.py:127` | `model(x, hidden=None)` → resets LSTM state |
| **Evaluation** | `src/eval.py:100` | `model(x, hidden=None)` → also resets state |
| **Documentation** | `src/train.py:99-100` | Comment: "Reset LSTM hidden state to avoid temporal leakage" |
| **Architecture** | `docs/ARCHITECTURE.md:ADR-001` | ADR documenting L=1 decision |
| **Tests** | `tests/test_model.py:150-180` | `test_lstm_state_reset()` |
| **Original Test** | `tests/test_shapes_and_reset.py:60-90` | `test_lstm_reset()` |
| **Verification** | Run: `pytest tests/test_model.py::test_lstm_state_reset -v` | Confirms state independence |

**Evidence:**
```bash
# Run state reset test
pytest tests/test_model.py::test_lstm_state_reset -v
# Expected: Different outputs with/without state reset

# Check training code
grep -n "hidden=None" src/train.py
# Output shows line 127: output, _ = model(x, hidden=None)
```

---

### Requirement 5: Evaluation Metrics and Plots

**Requirement:**
> Report MSE_train and MSE_test and show plots comparing prediction vs. ground truth for all 4 frequencies; MSE_train ≈ MSE_test indicates generalization.

| Evidence Type | Location | Description |
|---------------|----------|-------------|
| **MSE Computation** | `src/utils.py:215-226` | `compute_mse()` function |
| **Train MSE** | `src/train.py:358` | Computed during training loop |
| **Test MSE** | `src/train.py:361` | Computed during evaluation |
| **Final Report** | `src/train.py:394-396` | Displays best test loss |
| **Per-Frequency MSE** | `src/eval.py:449-453` | MSE for each of 4 frequencies |
| **Overall MSE** | `src/eval.py:426-432` | Overall test MSE and RMSE |
| **Plots** | `plots/f2_compare.png` | Detailed 3 Hz comparison |
| **Plots** | `plots/all_freqs_overlay.png` | All 4 frequencies grid |
| **Visualization Code** | `src/eval.py:138-288` | `plot_single_frequency()`, `plot_all_frequencies()` |
| **Tests** | `tests/test_eval.py:50-80` | Tests for plotting functions |
| **Verification** | Run: `python3 src/eval.py --data data/ --ckpt runs/best.pt` | Generates plots and MSE report |

**Evidence:**
```bash
# Run evaluation
python3 src/eval.py --data data/ --ckpt runs/best.pt --plots-dir plots/

# Expected output:
# Overall MSE: 0.00XXXX
# Overall RMSE: 0.0XXXX
#
# Per-frequency:
#   1.0 Hz → MSE: 0.00XXXX, MAE: 0.0XXXX
#   3.0 Hz → MSE: 0.00XXXX, MAE: 0.0XXXX
#   5.0 Hz → MSE: 0.00XXXX, MAE: 0.0XXXX
#   7.0 Hz → MSE: 0.00XXXX, MAE: 0.0XXXX
#
# Generated plots:
#   • f2_compare.png - Detailed analysis for 3 Hz
#   • all_freqs_overlay.png - Multi-frequency overview
```

**Generalization Check:**
```bash
# Train on training set
python3 src/train.py --data data/ --epochs 20

# Evaluate on both sets
python3 src/eval.py --data data/ --ckpt runs/best.pt --split train
python3 src/eval.py --data data/ --ckpt runs/best.pt --split test

# Compare MSE values - should be similar for good generalization
```

---

## Submission Guidelines

### 1. Product Requirements Document (PRD)

| Requirement | Location | Status |
|-------------|----------|--------|
| **PRD Document** | `docs/PRD.md` | ✅ Complete |
| **Functional Requirements** | `docs/PRD.md:40-120` | ✅ 10 requirements documented |
| **Non-Functional Requirements** | `docs/PRD.md:122-180` | ✅ 7 requirements documented |
| **User Stories** | `docs/PRD.md:182-250` | ✅ 8 user stories |
| **Acceptance Criteria** | `docs/PRD.md:252-320` | ✅ Per user story |
| **KPIs** | `docs/PRD.md:322-360` | ✅ Performance and quality metrics |
| **Changelog** | `docs/CHANGELOG_PRD.md` | ✅ Version history |

---

### 2. Architecture Documentation

| Requirement | Location | Status |
|-------------|----------|--------|
| **Architecture Doc** | `docs/ARCHITECTURE.md` | ✅ Complete |
| **System Overview** | `docs/ARCHITECTURE.md:10-50` | ✅ High-level design |
| **Component Diagram** | `docs/ARCHITECTURE.md:52-120` | ✅ Module interactions |
| **Data Flow** | `docs/ARCHITECTURE.md:122-180` | ✅ Pipeline description |
| **ADRs** | `docs/ARCHITECTURE.md:200-400` | ✅ 5 architectural decisions |
| **Technology Stack** | `docs/ARCHITECTURE.md:402-450` | ✅ Tools and libraries |
| **Changelog** | `docs/CHANGELOG_ARCHITECTURE.md` | ✅ Version history |

---

### 3. README

| Requirement | Location | Status |
|-------------|----------|--------|
| **README** | `README.md` | ✅ Complete |
| **Overview** | `README.md:10-25` | ✅ Project description |
| **Features** | `README.md:27-36` | ✅ Key capabilities |
| **Installation** | `README.md:38-65` | ✅ Setup instructions |
| **Quick Start** | `README.md:67-157` | ✅ Step-by-step guide |
| **CLI Reference** | `README.md:586-649` | ✅ All command options |
| **Examples** | `README.md:210-268` | ✅ Training output samples |
| **Verification** | `README.md:389-466` | ✅ How to confirm it works |

---

### 4. Modular Structure & Code Comments

| Requirement | Location | Status |
|-------------|----------|--------|
| **Modular Design** | `src/` directory | ✅ 5 focused modules |
| **data.py** | `src/data.py` | ✅ Dataset generation only |
| **model.py** | `src/model.py` | ✅ LSTM model definition |
| **train.py** | `src/train.py` | ✅ Training logic |
| **eval.py** | `src/eval.py` | ✅ Evaluation and plotting |
| **utils.py** | `src/utils.py` | ✅ Helper functions |
| **Docstrings** | All `.py` files | ✅ Google-style docstrings |
| **Code Comments** | Critical sections | ✅ State reset, validation |
| **Repository Structure** | `README.md:159-208` | ✅ Documented |

---

### 5. Configuration & Security

| Requirement | Location | Status |
|-------------|----------|--------|
| **Configuration** | `src/config_loader.py` | ✅ YAML/JSON support |
| **Environment Variables** | `src/config_loader.py:80-120` | ✅ Override support |
| **Security Scanning** | `security_check.py` | ✅ Comprehensive scanner |
| **Input Validation** | `src/*.py` | ✅ All CLI scripts |
| **Security Docs** | `docs/security_scanning.md` | ✅ 800+ lines |
| **Security Tests** | `tests/test_security.py` | ✅ 30+ tests |
| **.gitignore** | `.gitignore` | ✅ Secrets patterns |

---

### 6. Unit Tests & Edge Cases

| Requirement | Location | Status |
|-------------|----------|--------|
| **Test Suite** | `tests/` directory | ✅ 180+ tests |
| **Data Tests** | `tests/test_data.py` | ✅ 26 tests |
| **Model Tests** | `tests/test_model.py` | ✅ 38 tests |
| **Utils Tests** | `tests/test_utils.py` | ✅ 47 tests |
| **Config Tests** | `tests/test_config_loader.py` | ✅ 35 tests |
| **Train Tests** | `tests/test_train.py` | ✅ 14 tests |
| **Eval Tests** | `tests/test_eval.py` | ✅ 16 tests |
| **Security Tests** | `tests/test_security.py` | ✅ 30+ tests |
| **Edge Cases** | All test files | ✅ Negative values, empty data, corrupted files |
| **Coverage** | Run: `pytest --cov=src --cov-report=term` | ✅ 94% coverage |
| **Testing Docs** | `docs/testing.md` | ✅ Comprehensive guide |

---

### 7. Parameter Research

| Requirement | Location | Status |
|-------------|----------|--------|
| **Hidden Size** | `README.md:321-326` | ✅ 16, 32, 64 recommended |
| **Learning Rate** | `README.md:335-342` | ✅ 1e-4 to 1e-2 range |
| **Batch Size** | `README.md:335-342` | ✅ 256 recommended |
| **Scheduler** | `src/train.py:331-336` | ✅ ReduceLROnPlateau |
| **Performance Table** | `docs/performance_optimization.md:150-170` | ✅ Benchmarks |
| **GPU Scaling** | `docs/performance_optimization.md:172-185` | ✅ Batch size impact |

---

### 8. Notebook

| Requirement | Location | Status |
|-------------|----------|--------|
| **Exploration Notebook** | `notebooks/exploration.ipynb` | ✅ Complete |
| **Dataset Exploration** | `notebooks/exploration.ipynb:cells 1-5` | ✅ Signal visualization |
| **Model Training** | `notebooks/exploration.ipynb:cells 6-10` | ✅ Training demo |
| **Evaluation** | `notebooks/exploration.ipynb:cells 11-15` | ✅ Results analysis |
| **Visualizations** | `notebooks/exploration.ipynb:cells 16-20` | ✅ Plots and charts |

---

### 9. Visualization Guidelines

| Requirement | Location | Status |
|-------------|----------|--------|
| **Plot Functions** | `src/eval.py:138-288` | ✅ Comprehensive plotting |
| **Single Frequency Plot** | `plots/f2_compare.png` | ✅ Detailed 3 Hz analysis |
| **All Frequencies Plot** | `plots/all_freqs_overlay.png` | ✅ 2×2 grid |
| **MSE Annotations** | `src/eval.py:182-188, 263-272` | ✅ Metrics on plots |
| **Color Schemes** | `src/eval.py:230` | ✅ Distinct colors |
| **High DPI** | `src/eval.py:207, 284` | ✅ dpi=200 |
| **Documentation** | `README.md:360-386` | ✅ Plot descriptions |

---

### 10. UX/CLI Documentation

| Requirement | Location | Status |
|-------------|----------|--------|
| **CLI Help** | All `src/*.py` | ✅ argparse with examples |
| **data.py Help** | `src/data.py:165-195` | ✅ Examples in epilog |
| **train.py Help** | `src/train.py:183-206` | ✅ Examples in epilog |
| **eval.py Help** | `src/eval.py:294-320` | ✅ Examples in epilog |
| **Error Messages** | All `src/*.py` | ✅ Clear validation errors |
| **CLI Reference** | `README.md:586-649` | ✅ All options documented |
| **Usage Examples** | `README.md:67-157` | ✅ Step-by-step |

---

### 11. Git Workflow & Prompt Log

| Requirement | Location | Status |
|-------------|----------|--------|
| **Git Workflow Guide** | `docs/git_workflow.md` | ✅ 800+ lines |
| **Branch Conventions** | `docs/git_workflow.md:19-67` | ✅ feature/, fix/, docs/, etc. |
| **Commit Guidelines** | `docs/git_workflow.md:70-193` | ✅ Conventional commits |
| **PR Process** | `docs/git_workflow.md:196-346` | ✅ Review checklist |
| **Prompt Log** | `docs/prompt_log.md` | ✅ All AI interactions |
| **Lessons Learned** | `docs/prompt_log.md:each entry` | ✅ Reflections |

---

### 12. Cost/Maintainability

| Requirement | Location | Status |
|-------------|----------|--------|
| **Dependencies** | `requirements.txt` | ✅ Minimal (3 core packages) |
| **No External APIs** | N/A | ✅ Self-contained |
| **Training Cost** | `docs/performance_optimization.md:150-160` | ✅ < 10 min CPU |
| **GPU Cost** | `docs/performance_optimization.md:150-160` | ✅ < 2 min GPU |
| **Storage** | `README.md:179-195` | ✅ < 10 MB total |
| **Maintainability** | `docs/ARCHITECTURE.md:500-550` | ✅ Modular design |

---

### 13. ISO 25010 Quality Checklist

| Requirement | Location | Status |
|-------------|----------|--------|
| **Quality Checklist** | `docs/quality_checklist.md` | ✅ Complete |
| **8 Characteristics** | `docs/quality_checklist.md:40-250` | ✅ All rated |
| **Evidence Links** | Each characteristic | ✅ Files/tests linked |
| **Ratings** | `docs/quality_checklist.md` | ✅ Stars + justification |
| **Improvements** | `docs/quality_checklist.md` | ✅ Areas noted |
| **Submission Checklist** | `docs/quality_checklist.md:252-320` | ✅ All deliverables |

---

## ISO 25010 Quality Characteristics

### Evidence Mapping

| Characteristic | Rating | Evidence Location |
|----------------|--------|-------------------|
| **Functional Suitability** | ⭐⭐⭐⭐⭐ | `tests/test_*.py` (180+ tests), `README.md:389-466` (verification) |
| **Performance Efficiency** | ⭐⭐⭐⭐⭐ | `docs/performance_optimization.md`, GPU support in `src/utils.py:229-297` |
| **Compatibility** | ⭐⭐⭐⭐ | Works on macOS/Linux/Windows, Python 3.8+, `requirements.txt` |
| **Usability** | ⭐⭐⭐⭐⭐ | CLI help in all scripts, `README.md:67-157`, clear error messages |
| **Reliability** | ⭐⭐⭐⭐⭐ | 94% test coverage, error handling, checkpointing in `src/utils.py:45-148` |
| **Security** | ⭐⭐⭐⭐⭐ | `security_check.py`, input validation, `docs/security_scanning.md` |
| **Maintainability** | ⭐⭐⭐⭐⭐ | Modular design, docstrings, `docs/ARCHITECTURE.md`, testing framework |
| **Portability** | ⭐⭐⭐⭐ | Cross-platform, virtual env support, no OS-specific code |

---

## How to Verify

### End-to-End Verification Commands

```bash
# 1. Clone and setup
git clone https://github.com/TalBarda8/lstm-sine-demixer.git
cd lstm-sine-demixer
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. Generate dataset (Requirement 1 & 2)
python3 src/data.py --out data/ --train-seed 1 --test-seed 2

# Verify:
python3 -c "import numpy as np; m=np.load('data/metadata.npz'); print(f'Frequencies: {m[\"freqs\"]}, Seeds: train={m[\"train_seed\"]}, test={m[\"test_seed\"]}')"
# Expected: Frequencies: [1. 3. 5. 7.], Seeds: train=1, test=2

# 3. Run tests (All submission guidelines)
pytest tests/ --cov=src --cov-report=term-missing
# Expected: 180+ tests pass, 94% coverage

# 4. Train model (Requirement 4)
python3 src/train.py --data data/ --epochs 20 --batch-size 256

# Verify state reset in code:
grep -n "hidden=None" src/train.py src/eval.py
# Expected: Shows state reset in training and evaluation

# 5. Evaluate model (Requirement 5)
python3 src/eval.py --data data/ --ckpt runs/best.pt --plots-dir plots/ --split test

# Verify outputs exist:
ls plots/
# Expected: f2_compare.png, all_freqs_overlay.png

# 6. Check generalization
python3 src/eval.py --data data/ --ckpt runs/best.pt --split train | grep "Overall MSE"
python3 src/eval.py --data data/ --ckpt runs/best.pt --split test | grep "Overall MSE"
# Expected: Train MSE ≈ Test MSE (< 0.01 difference for good generalization)

# 7. Security scan
python3 security_check.py
# Expected: No critical issues

# 8. Performance profiling
cat logs/performance.json
# Expected: JSON with timing, throughput, device info

# 9. Documentation verification
ls docs/
# Expected: PRD.md, ARCHITECTURE.md, performance_optimization.md, security_scanning.md,
#           quality_checklist.md, traceability_matrix.md, testing.md, git_workflow.md, prompt_log.md

# 10. Cross-reference check
grep -r "docs/" README.md docs/*.md
# Expected: All docs cross-reference each other correctly
```

---

## Summary

### Compliance Status

✅ **All Assignment Requirements Met:**
1. ✅ Dataset generation with mixed signals and clean targets
2. ✅ Different seeds for train/test split
3. ✅ Correct model I/O format [S[t], C] → clean sinus
4. ✅ L=1 training with state reset (no temporal leakage)
5. ✅ MSE reporting and 4-frequency plots

✅ **All Submission Guidelines Met:**
1. ✅ PRD with requirements, user stories, KPIs
2. ✅ Architecture doc with ADRs
3. ✅ Comprehensive README
4. ✅ Modular structure with docstrings
5. ✅ Configuration and security features
6. ✅ 180+ tests with 94% coverage
7. ✅ Parameter research documented
8. ✅ Exploration notebook
9. ✅ Visualization with plots
10. ✅ CLI documentation with examples
11. ✅ Git workflow and prompt log
12. ✅ Cost-effective, maintainable
13. ✅ ISO 25010 quality checklist

✅ **Recent Improvements Integrated:**
- ✅ GPU optimization and performance profiling
- ✅ Security scanning and input validation
- ✅ All documentation updated

---

**For Graders:**

This traceability matrix provides a complete map from requirements to implementation. Every claim can be verified by:
1. Running the commands in the "How to Verify" section
2. Inspecting the files at the specified line numbers
3. Reviewing the test outputs and generated artifacts

All evidence is reproducible and auditable.

---

**Last Verified:** 2024-11-14
**Version:** 1.0
**Maintainer:** Project Team
