# Architecture Document Creation Changelog

**Date:** 2025-11-12
**Task:** Task 2 – Architecture Document Creation
**Document:** `docs/ARCHITECTURE.md`

---

## Table of Contents

- [Summary](#summary)
- [What Was Added](#what-was-added)
  - [New File Created](#new-file-created)
- [Document Structure](#document-structure)
  - [Section 1: System Overview](#section-1-system-overview)
  - [Section 2: Context Diagram](#section-2-context-diagram)
  - [Section 3: Container Diagram](#section-3-container-diagram)
  - [Section 4: Component Interactions](#section-4-component-interactions)
  - [Section 5: Data Flow](#section-5-data-flow)
  - [Section 6: Deployment Architecture](#section-6-deployment-architecture)
  - [Section 7: Architecture Decision Records (ADRs)](#section-7-architecture-decision-records-adrs)
  - [Section 8: Technology Stack](#section-8-technology-stack)
  - [Section 9: Quality Attributes](#section-9-quality-attributes)
  - [Section 10: Constraints and Assumptions](#section-10-constraints-and-assumptions)
  - [Appendix A: File Structure](#appendix-a-file-structure)
  - [Appendix B: Key Algorithms](#appendix-b-key-algorithms)
- [Sources Used](#sources-used)
  - [Information Extracted From](#information-extracted-from)
  - [New Content Created](#new-content-created)
- [What Was NOT Changed](#what-was-not-changed)
- [Diagrams Created (ASCII Format)](#diagrams-created-ascii-format)
- [Key Architectural Insights Documented](#key-architectural-insights-documented)
  - [Design Patterns](#design-patterns)
  - [Critical Design Decisions](#critical-design-decisions)
  - [Component Responsibilities](#component-responsibilities)
  - [Data Flow Stages](#data-flow-stages)
- [Verification Checklist](#verification-checklist)
- [Benefits](#benefits)
  - [For Development](#for-development)
  - [For Maintenance](#for-maintenance)
  - [For Academic Submission](#for-academic-submission)
- [Next Steps](#next-steps)

---

## Summary
Created comprehensive Architecture Document covering system structure, component interactions, data flow, deployment, and architectural decisions.

## What Was Added

### New File Created
**`docs/ARCHITECTURE.md`** (26 KB) – Complete architecture documentation with 10 major sections + 2 appendices

---

## Document Structure

### Section 1: System Overview
- Purpose: LSTM-based signal demixing system
- Key characteristics: Pipeline-based, CLI application
- System boundaries (in/out of scope)

### Section 2: Context Diagram
- **System context** with external actors:
  - User (Student, Researcher, TA)
  - File System (data/, runs/, plots/)
  - External dependencies (PyTorch, NumPy, Matplotlib)
- Actor descriptions table

### Section 3: Container Diagram
- **High-level container view** (ASCII diagram):
  - CLI Interface layer (data.py, train.py, eval.py, tests/)
  - Core Modules layer (4 main modules)
  - Support Modules layer (utils.py)
  - External Libraries layer (torch, numpy, matplotlib)
- Container responsibilities table with dependencies

### Section 4: Component Interactions
- **4.1 Dataset Generation Flow**
  - Detailed flowchart of SineWaveDataset operations
  - Key classes and methods

- **4.2 Model Architecture Flow**
  - SineDemixerLSTM component diagram
  - forward() and init_hidden() flows

- **4.3 Training Loop Flow**
  - Epoch loop with state reset (hidden=None)
  - Batch processing details
  - Checkpoint saving logic

- **4.4 Evaluation Flow**
  - Prediction generation
  - MSE computation
  - Per-frequency extraction and plotting

- **4.5 Cross-Module Dependencies**
  - Dependency graph showing all inter-module calls

### Section 5: Data Flow
- **5.1 End-to-End Pipeline**
  - 3-step flow: Generation → Training → Evaluation
  - Input/output for each step

- **5.2 Data Transformations**
  - Visual flow from raw parameters to final plots
  - Transformation stages with formulas

- **5.3 Data Formats Table**
  - 8 stages with format, shape, and description
  - Raw signal → Dataset → Model I/O → Checkpoint → Plot

### Section 6: Deployment Architecture
- **6.1 Runtime Environment**
  - 4-layer deployment view:
    - Execution Environment (OS, Python, Shell)
    - Virtual Environment (dependencies)
    - Application Code (src/, tests/)
    - File System (data/, runs/, plots/)

- **6.2 Execution Workflow**
  - Sequential CLI commands with examples

- **6.3 Hardware Requirements**
  - Minimum and recommended specs table

- **6.4 Performance Characteristics**
  - Timing benchmarks for each operation

### Section 7: Architecture Decision Records (ADRs)
Created **5 comprehensive ADRs**:

#### **ADR-001: Use Sequence Length L=1 (No Temporal Dependency)**
- **Status:** Accepted
- **Context:** Assignment requires independent samples
- **Decision:** seq_len=1 with state reset (hidden=None)
- **Alternatives:** L=1 vs L=10 vs L=full (comparison table)
- **Consequences:** Pros/cons analysis
- **Implementation:** Code snippet from train.py:96
- **Verification:** Unit test confirmation

#### **ADR-002: Use LSTM Instead of Simpler Models**
- **Status:** Accepted
- **Context:** Assignment requires LSTM
- **Decision:** Single-layer LSTM with 32 hidden units
- **Alternatives:** LSTM vs MLP vs 1D-CNN vs Transformer (table)
- **Consequences:** Trade-offs analysis
- **Implementation:** Code snippet from model.py:38-43

#### **ADR-003: Separate Train/Test Seeds**
- **Status:** Accepted
- **Context:** Need reproducible, independent evaluation
- **Decision:** Fixed seeds (train=1, test=2)
- **Alternatives:** Separate seeds vs same seed vs no seed vs k-fold (table)
- **Consequences:** Reproducibility benefits
- **Implementation:** Code snippet from data.py:131,137
- **Rationale:** Arbitrary but documented seeds

#### **ADR-004: Use MSE Loss Instead of MAE**
- **Status:** Accepted
- **Context:** Need regression loss function
- **Decision:** Mean Squared Error (MSE)
- **Alternatives:** MSE vs MAE vs Huber vs Custom (table)
- **Consequences:** Smooth gradients, standard choice
- **Implementation:** Code snippet from train.py:204
- **Justification:** Bounded range, no outliers

#### **ADR-005: Single Model for All Frequencies**
- **Status:** Accepted
- **Context:** 4 frequencies to extract
- **Decision:** Single shared LSTM with one-hot input
- **Alternatives:** Single vs 4 separate vs multi-task (table)
- **Consequences:** Simpler deployment, shared learning
- **Results:** Successful frequency selection learning

### Section 8: Technology Stack
- **8.1 Core Technologies Table**
  - Python 3.8+, PyTorch 2.0+, NumPy 1.21+, Matplotlib 3.5+

- **8.2 Module Dependencies**
  - Tree structure showing torch, numpy, matplotlib sub-modules

- **8.3 Development Tools**
  - Git, GitHub, venv, argparse

### Section 9: Quality Attributes
- **9.1 Performance:** Speed and memory metrics
- **9.2 Reliability:** Determinism, error handling
- **9.3 Maintainability:** Modularity, documentation
- **9.4 Usability:** CLI, visualization
- **9.5 Portability:** Cross-platform support

### Section 10: Constraints and Assumptions
- **10.1 Technical Constraints:** Hardware, scale, real-time
- **10.2 Design Assumptions:** Synthetic data, fixed frequencies
- **10.3 Academic Context:** Assignment-driven decisions

### Appendix A: File Structure
- Complete directory tree with descriptions
- Shows all modules, data, checkpoints, plots

### Appendix B: Key Algorithms
- **B.1 Signal Generation Formula:** Mathematical definitions
- **B.2 Training Algorithm:** Pseudocode

---

## Sources Used

### Information Extracted From:
1. **README.md** (lines 83-100) – Basic model architecture diagram, design decisions
2. **src/data.py** – Dataset generation logic, signal formulas
3. **src/model.py** – LSTM architecture, forward pass
4. **src/train.py** – Training loop, state reset (line 96), checkpointing
5. **src/eval.py** – Evaluation flow, plotting functions
6. **src/utils.py** – Utility functions, checkpoint management
7. **tests/test_shapes_and_reset.py** – State reset verification
8. **docs/PRD.md** – Requirements and deliverables

### New Content Created:
- **Context Diagram:** System-level view with external actors
- **Container Diagram:** Module-level architecture (4 layers)
- **Component Interactions:** 5 detailed interaction flows
- **Data Flow:** End-to-end pipeline with transformations
- **Deployment Architecture:** 4-layer runtime environment
- **5 ADRs:** Comprehensive decision records with alternatives
- **ASCII Diagrams:** 10+ text-based diagrams for clarity
- **Performance Metrics:** Timing benchmarks from testing
- **File Structure:** Complete directory tree
- **Key Algorithms:** Formulas and pseudocode

---

## What Was NOT Changed
- No existing code files modified
- No existing documentation modified
- No configuration files changed

---

## Diagrams Created (ASCII Format)

1. **System Context Diagram** – Users, system, file system
2. **Container Diagram** – 4-layer architecture view
3. **Dataset Generation Flow** – SineWaveDataset operations
4. **Model Architecture Flow** – LSTM forward pass
5. **Training Loop Flow** – Epoch and batch processing
6. **Evaluation Flow** – Prediction and plotting
7. **Cross-Module Dependencies** – Dependency graph
8. **End-to-End Pipeline** – 3-step data flow
9. **Data Transformations** – Raw to final output
10. **Deployment View** – Runtime environment layers

All diagrams use ASCII art for maximum compatibility (no external tools required).

---

## Key Architectural Insights Documented

### Design Patterns
- **Pipeline Pattern:** Data → Train → Evaluate
- **Modular Design:** Clear separation of concerns
- **Factory Pattern:** `create_model()` function
- **Strategy Pattern:** Configurable hyperparameters via CLI

### Critical Design Decisions
1. **L=1 State Reset:** Prevents temporal leakage (ADR-001)
2. **Single Shared Model:** One model for all frequencies (ADR-005)
3. **Separate Seeds:** Train/test independence (ADR-003)
4. **MSE Loss:** Standard regression metric (ADR-004)
5. **LSTM Choice:** Meets assignment requirements (ADR-002)

### Component Responsibilities
- `data.py` → Dataset generation
- `model.py` → LSTM architecture
- `train.py` → Training loop
- `eval.py` → Evaluation and visualization
- `utils.py` → Shared utilities

### Data Flow Stages
1. Parameters → Signal generation
2. Signals → Dataset samples
3. Dataset → Model training
4. Model → Predictions
5. Predictions → Visualizations

---

## Verification Checklist

✅ Context diagram shows external actors and system boundaries
✅ Container diagram identifies all modules and layers
✅ Component interactions documented with flow diagrams
✅ Deployment flow includes CLI commands and environment
✅ 5 ADRs created with alternatives, consequences, implementation
✅ All diagrams in ASCII format (no external dependencies)
✅ Code snippets reference specific file:line locations
✅ Performance metrics included (timing, memory)
✅ Technology stack fully documented
✅ Quality attributes covered (performance, reliability, etc.)

---

## Benefits

### For Development
- Clear module boundaries and responsibilities
- Documented design decisions with rationale
- Component interaction reference for debugging

### For Maintenance
- Architecture overview for new contributors
- ADRs explain "why" behind design choices
- Deployment instructions for reproduction

### For Academic Submission
- Demonstrates systems thinking
- Shows understanding of software architecture
- Meets M.Sc. documentation standards

---

## Next Steps
- **Task 3:** Update README with links to architecture documentation
- **Task 4:** Add configuration and security documentation
- **Future:** Add UML diagrams (optional enhancement)

---

**Status:** ✅ Complete – Ready for review
