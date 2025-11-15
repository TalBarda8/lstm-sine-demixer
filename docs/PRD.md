# Product Requirements Document (PRD)
## LSTM Sine Wave Demixer

**Version:** 1.0
**Date:** 2025-11-12
**Project:** LSTM-based Frequency Extraction from Mixed Signals
**Course:** M.Sc. LLMs in Multi-Agent Environments

---

## Table of Contents

- [1. Project Goal and Background](#1-project-goal-and-background)
  - [1.1 Purpose](#11-purpose)
  - [1.2 Background](#12-background)
  - [1.3 Core Challenge](#13-core-challenge)
- [2. Functional Requirements](#2-functional-requirements)
  - [2.1 Input Specifications](#21-input-specifications)
  - [2.2 Output Specifications](#22-output-specifications)
  - [2.3 Data Requirements](#23-data-requirements)
  - [2.4 Model Architecture](#24-model-architecture)
  - [2.5 Training Requirements](#25-training-requirements)
  - [2.6 Evaluation Metrics](#26-evaluation-metrics)
- [3. Non-Functional Requirements](#3-non-functional-requirements)
  - [3.1 Reproducibility](#31-reproducibility)
  - [3.2 Performance](#32-performance)
  - [3.3 Maintainability](#33-maintainability)
  - [3.4 Scalability](#34-scalability)
  - [3.5 Compatibility](#35-compatibility)
  - [3.6 Security](#36-security)
- [4. User Stories / Use Cases](#4-user-stories--use-cases)
  - [4.1 Primary Users](#41-primary-users)
  - [4.2 User Stories](#42-user-stories)
- [5. Acceptance Criteria](#5-acceptance-criteria)
  - [5.1 Dataset Generation](#51-dataset-generation)
  - [5.2 Model Architecture](#52-model-architecture)
  - [5.3 Training Process](#53-training-process)
  - [5.4 Performance Metrics](#54-performance-metrics)
  - [5.5 Evaluation and Visualization](#55-evaluation-and-visualization)
  - [5.6 Testing and Validation](#56-testing-and-validation)
- [6. KPIs and Deliverables](#6-kpis-and-deliverables)
  - [6.1 Key Performance Indicators (KPIs)](#61-key-performance-indicators-kpis)
  - [6.2 Primary Deliverables](#62-primary-deliverables)
  - [6.3 Success Criteria](#63-success-criteria)
- [7. Out of Scope](#7-out-of-scope)
  - [7.1 Intentionally Not Implemented](#71-intentionally-not-implemented)
  - [7.2 Future Enhancements (Deferred)](#72-future-enhancements-deferred)
- [8. References](#8-references)
  - [8.1 Course Assignment](#81-course-assignment)
  - [8.2 Technical References](#82-technical-references)
  - [8.3 Software Engineering Guidelines](#83-software-engineering-guidelines)
  - [8.4 Repository](#84-repository)
- [9. Revision History](#9-revision-history)
- [10. Approval and Sign-off](#10-approval-and-sign-off)

---

## 1. Project Goal and Background

### 1.1 Purpose
Develop and train an LSTM neural network that extracts individual pure sine waves from a noisy mixed signal containing four base frequencies.

### 1.2 Background
- **Problem:** In signal processing, separating overlapping frequency components from a mixed signal is a common challenge.
- **Solution:** Use LSTM's sequential learning capabilities to learn frequency-specific patterns and reconstruct clean sine waves.
- **Academic Context:** This project fulfills Assignment 2 requirements for demonstrating deep learning applications in signal processing.

### 1.3 Core Challenge
Given a mixed signal `S(t)` composed of 4 sinusoids with random amplitude and phase noise, the system must:
- Accept a one-hot vector `C` indicating the target frequency
- Output the corresponding clean sine wave `Target_i(t) = sin(2π·f_i·t)`

---

## 2. Functional Requirements

### 2.1 Input Specifications
- **Mixed Signal:** `S(t) = (1/4) × Σ[A_i × sin(2π·f_i·t + φ_i)]`
  - Four base frequencies: f₁=1Hz, f₂=3Hz, f₃=5Hz, f₄=7Hz
  - Amplitude noise: `A_i ~ Uniform(0.8, 1.2)`
  - Phase noise: `φ_i ~ Uniform(0, 2π)`
- **Frequency Selector:** One-hot vector `C = [C₁, C₂, C₃, C₄]`
  - Indicates which frequency to extract
- **Input Format:** `[S[t], C₁, C₂, C₃, C₄]` (5-dimensional vector per time step)

### 2.2 Output Specifications
- **Clean Sine Wave:** Single scalar value per time step
- **Target Formula:** `Target_i(t) = sin(2π·f_i·t)` for the selected frequency
- **Range:** [-1, 1] (standard sine wave amplitude)

### 2.3 Data Requirements
- **Sampling Rate:** 1000 Hz
- **Duration:** 10 seconds per signal (10,000 samples)
- **Training Set:** 40,000 samples minimum (seed=1 for reproducibility)
- **Test Set:** 40,000 samples minimum (seed=2 for reproducibility)
- **Data Split:** Separate random seeds ensure train/test independence

### 2.4 Model Architecture
- **Network Type:** LSTM (Long Short-Term Memory)
- **Input Dimension:** 5 (signal value + 4 one-hot components)
- **Hidden Size:** 32 units
- **Number of Layers:** 1
- **Output Dimension:** 1 (reconstructed sine value)
- **Sequence Length:** L=1 (no temporal dependency between samples)

### 2.5 Training Requirements
- **Loss Function:** Mean Squared Error (MSE)
- **Optimizer:** Adam (lr=1e-3, weight_decay=1e-5)
- **Batch Size:** 256
- **Epochs:** 20 minimum
- **State Management:** LSTM hidden state must reset between samples (`hidden=None`)
- **Scheduler:** ReduceLROnPlateau (factor=0.5, patience=5)

### 2.6 Evaluation Metrics
- **Primary Metric:** MSE (Mean Squared Error) on test set
- **Per-Frequency MSE:** Individual MSE for each of the 4 frequencies
- **Generalization Check:** `|MSE_train - MSE_test|` should be minimal

---

## 3. Non-Functional Requirements

### 3.1 Reproducibility
- Fixed random seeds for dataset generation (train=1, test=2)
- Fixed seed for model training (default=42)
- Deterministic training with `torch.backends.cudnn.deterministic = True`
- Version-locked dependencies in `requirements.txt`

### 3.2 Performance
- **Training Time:** < 10 minutes on CPU for 20 epochs with 40k samples
- **Inference Speed:** Real-time capable (> 1000 samples/sec on CPU)
- **Memory Footprint:** < 500 MB for model + data
- **Target Accuracy:** MSE < 0.01 on test set

### 3.3 Maintainability
- Modular codebase with clear separation of concerns
- Comprehensive docstrings for all classes and functions
- Unit tests covering core functionality
- Configuration via command-line arguments (no hardcoded paths)

### 3.4 Scalability
- Support for different sampling rates via `--fs` parameter
- Configurable signal duration via `--tmax` parameter
- Flexible LSTM hidden size via `--hidden` parameter
- Extensible to additional frequencies with minimal code changes

### 3.5 Compatibility
- **Python Version:** 3.8+
- **PyTorch Version:** 2.0+ (with backward compatibility to 1.9)
- **Platform:** Cross-platform (macOS, Linux, Windows)
- **Hardware:** CPU-only support (GPU optional)

### 3.6 Security
- No external API calls or network dependencies
- No sensitive data storage
- Local file operations only
- Safe random seed usage (not cryptographic, appropriate for ML)

---

## 4. User Stories / Use Cases

### 4.1 Primary Users
- **M.Sc. Students:** Running the system to fulfill course assignments
- **Researchers:** Experimenting with LSTM-based signal demixing
- **Teaching Assistants:** Evaluating student submissions

### 4.2 User Stories

**US-1: Data Scientist – Dataset Generation**
> "As a data scientist, I want to generate synthetic mixed signals with controlled noise parameters so that I can train and evaluate the demixer model consistently."

**Acceptance:**
- CLI command generates train/test datasets with specified size
- Datasets are saved in `.npz` format with clear structure
- Metadata includes sampling rate, frequencies, and seeds

---

**US-2: ML Engineer – Model Training**
> "As an ML engineer, I want to train the LSTM model with automatic checkpoint saving so that I can resume training and deploy the best-performing model."

**Acceptance:**
- Training runs with configurable hyperparameters
- Best model saved based on test loss
- Training progress printed each epoch (train loss, test loss)

---

**US-3: Researcher – Model Evaluation**
> "As a researcher, I want to visualize predicted vs ground truth sine waves for all frequencies so that I can verify the model learned correct frequency separation."

**Acceptance:**
- Evaluation script generates comparison plots
- Individual plots show predicted (red) vs ground truth (blue)
- Grid plot displays all 4 frequencies with MSE annotations

---

**US-4: Teaching Assistant – Quality Verification**
> "As a TA, I want to run unit tests to verify the implementation meets assignment requirements so that I can grade submissions objectively."

**Acceptance:**
- Unit tests cover data shapes, model architecture, and state reset
- All tests pass with clear pass/fail indicators
- Tests confirm L=1 (no temporal leakage between samples)

---

**US-5: Student – End-to-End Workflow**
> "As a student, I want to run the complete pipeline from data generation to visualization so that I can submit a working assignment with evidence of learning."

**Acceptance:**
- Clear step-by-step instructions in README
- All commands run without errors
- Final plots demonstrate successful frequency extraction

---

## 5. Acceptance Criteria

### 5.1 Dataset Generation
- ✅ Generates mixed signals with 4 frequencies (1, 3, 5, 7 Hz)
- ✅ Applies random amplitude (0.8-1.2) and phase (0-2π) noise
- ✅ Creates ground truth targets as clean sine waves
- ✅ Uses separate seeds for train (seed=1) and test (seed=2)
- ✅ Outputs `.npz` files with X (inputs) and y (targets)

### 5.2 Model Architecture
- ✅ LSTM with input_dim=5, hidden_size=32, num_layers=1, output_dim=1
- ✅ Accepts input shape: `(batch, seq_len=1, input_dim=5)`
- ✅ Returns output shape: `(batch, seq_len=1, output_dim=1)`
- ✅ Supports hidden state reset via `hidden=None`

### 5.3 Training Process
- ✅ Trains on all 4 frequencies simultaneously
- ✅ Resets LSTM hidden state between samples (L=1 enforcement)
- ✅ Monitors both train and test loss each epoch
- ✅ Saves best model checkpoint based on test loss
- ✅ Uses ReduceLROnPlateau scheduler for adaptive learning rate

### 5.4 Performance Metrics
- ✅ **Target:** MSE_test < 0.01 (high accuracy)
- ✅ **Generalization:** |MSE_train - MSE_test| < 0.005 (no overfitting)
- ✅ **Per-Frequency:** All 4 frequencies achieve similar MSE (balanced learning)

### 5.5 Evaluation and Visualization
- ✅ Computes overall MSE on test set
- ✅ Computes per-frequency MSE for each of 4 frequencies
- ✅ Generates detailed plot for f=3Hz (predicted vs ground truth + input signal)
- ✅ Generates grid plot for all 4 frequencies with MSE annotations
- ✅ Predicted sine waves visually overlap ground truth

### 5.6 Testing and Validation
- ✅ Unit tests verify data generation shapes
- ✅ Unit tests verify model input/output dimensions
- ✅ Unit tests confirm LSTM state reset functionality
- ✅ Training simulation test confirms proper state management

---

## 6. KPIs and Deliverables

### 6.1 Key Performance Indicators (KPIs)

| KPI | Target | Measurement Method |
|-----|--------|-------------------|
| Test MSE | < 0.01 | `compute_mse(predictions, targets)` |
| Train/Test Gap | < 0.005 | `abs(train_mse - test_mse)` |
| Per-Frequency MSE | All < 0.015 | Individual MSE for each frequency |
| Training Time | < 10 min (CPU) | Wall-clock time for 20 epochs |
| Unit Test Pass Rate | 100% | All tests in `test_shapes_and_reset.py` |
| Code Coverage | > 80% | (Future: pytest-cov) |

### 6.2 Primary Deliverables

**Code Artifacts:**
- ✅ `src/data.py` – Dataset generation module
- ✅ `src/model.py` – LSTM model architecture
- ✅ `src/train.py` – Training loop with checkpointing
- ✅ `src/eval.py` – Evaluation and plotting
- ✅ `src/utils.py` – Helper functions
- ✅ `tests/test_shapes_and_reset.py` – Unit tests

**Data Artifacts:**
- `data/train.npz` – Training dataset (generated)
- `data/test.npz` – Test dataset (generated)
- `data/metadata.npz` – Dataset metadata

**Model Artifacts:**
- `runs/best.pt` – Best model checkpoint (test loss optimized)
- `runs/latest.pt` – Latest epoch checkpoint

**Visualization Artifacts:**
- `plots/f2_compare.png` – Detailed comparison for 3Hz frequency
- `plots/all_freqs_overlay.png` – Grid view of all 4 frequencies

**Documentation Artifacts:**
- ✅ `README.md` – User-facing documentation
- ✅ `docs/PRD.md` – Product Requirements Document (this file)
- 🔄 `docs/ARCHITECTURE.md` – System architecture (next task)
- 🔄 `docs/QUALITY_CHECKLIST.md` – ISO 25010 compliance (future)

**Configuration Files:**
- ✅ `requirements.txt` – Python dependencies
- ✅ `.gitignore` – Git exclusions (if present)

### 6.3 Success Criteria
The project is considered **complete** when:
1. All unit tests pass
2. Training completes with MSE < 0.01
3. Visualization plots clearly show predicted sine waves match ground truth
4. All deliverables are committed to Git repository
5. Documentation meets M.Sc. submission standards

---

## 7. Out of Scope

### 7.1 Intentionally Not Implemented

**Complex Signal Processing:**
- ❌ Real-world audio signal processing (only synthetic sine waves)
- ❌ Variable number of frequency components (fixed at 4)
- ❌ Non-sinusoidal waveforms (square, sawtooth, etc.)
- ❌ Time-varying frequencies (chirps, frequency modulation)

**Advanced Model Features:**
- ❌ Multi-layer LSTM (only 1 layer as per requirements)
- ❌ Attention mechanisms or Transformers
- ❌ Bidirectional LSTM (forward-only)
- ❌ Model ensembling or multi-task learning

**Production Features:**
- ❌ REST API or web interface
- ❌ Real-time streaming inference
- ❌ Distributed training (single-GPU/CPU only)
- ❌ Model quantization or compression
- ❌ Deployment to cloud or edge devices

**Advanced Evaluation:**
- ❌ Cross-validation (single train/test split)
- ❌ Hyperparameter tuning automation (manual configuration)
- ❌ Adversarial robustness testing
- ❌ Explainability/interpretability analysis (SHAP, LIME)

**Data Augmentation:**
- ❌ Dynamic noise injection during training
- ❌ Data augmentation techniques
- ❌ Transfer learning from pre-trained models

### 7.2 Future Enhancements (Deferred)
- Support for arbitrary frequency sets
- Real-time microphone input processing
- Interactive visualization dashboard
- Model performance profiling and optimization
- Containerization (Docker)
- CI/CD pipeline automation

---

## 8. References

### 8.1 Course Assignment
- **Source:** Dr. Segal Yoram – "Developing an LSTM System for Frequency Extraction from a Mixed Signal"
- **Course:** M.Sc. LLMs in Multi-Agent Environments, Year 2
- **Institution:** [University Name]
- **Semester:** [Semester Info]

### 8.2 Technical References
- **PyTorch LSTM Documentation:** [pytorch.org/docs/stable/generated/torch.nn.LSTM](https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html)
- **MSE Loss Function:** [pytorch.org/docs/stable/generated/torch.nn.MSELoss](https://pytorch.org/docs/stable/generated/torch.nn.MSELoss.html)
- **Signal Processing Fundamentals:** Oppenheim & Schafer, "Discrete-Time Signal Processing"

### 8.3 Software Engineering Guidelines
- **Dr. Segal Yoram's M.Sc. Guidelines:** "Guidelines for Submitting Excellent Software for M.Sc."
- **ISO/IEC 25010:** Software Quality Model (upcoming compliance check)
- **PEP 8:** Python Style Guide

### 8.4 Repository
- **GitHub:** [TalBarda8/lstm-sine-demixer](https://github.com/TalBarda8/lstm-sine-demixer)
- **License:** MIT

---

## 9. Revision History

| Version | Date | Author | Changes |
|---------|------|--------|---------|
| 1.0 | 2025-11-12 | Claude Code | Initial PRD creation based on existing codebase and assignment requirements |

---

## 10. Approval and Sign-off

**Document Owner:** [Student Name]
**Reviewer:** Dr. Segal Yoram
**Status:** ✅ Draft Ready for Review

---

**End of PRD**
