# fMRI Connectivity-Based Craving Prediction

Research software for machine-learning-based prediction of subjective craving using fMRI functional connectivity features.

## Overview

This repository provides a modular implementation of computational methods for functional connectivity analysis and predictive modeling, including:

- Functional connectivity feature extraction and vectorization
- Principal component analysis (PCA)
- ANOVA-based feature selection
- Machine-learning-based regression and classification
- Participant-level cross-validation
- Predictive performance evaluation

The workflow is designed to support methodological exploration and reuse in addiction neuroscience and clinical neuroimaging research.

## Repository Structure

- `src/brainnetome_connectivity.py`: Core computational methods for connectivity-based regression and classification.
- `tests/`: Automated software testing using synthetic data.
- `requirements.txt`: Python software dependencies.

## Installation

```bash
python -m pip install -r requirements.txt
```

## Available Analyses

### PCA-Based Regression

```bash
python -m src.brainnetome_connectivity --mat YOUR_DATA.mat --task regression --method pca
```

### ANOVA-Based Regression

```bash
python -m src.brainnetome_connectivity --mat YOUR_DATA.mat --task regression --method anova
```

### Classification

```bash
python -m src.brainnetome_connectivity --mat YOUR_DATA.mat --task classification
```

## Input Format

The current implementation accepts MATLAB data files containing:

- `Z_in`: Functional connectivity matrices.
- `b_in`: Craving ratings.

The workflow operates on 246 × 246 connectivity matrices, corresponding to 30,135 unique undirected connectivity features after excluding self-connections.

The current implementation assumes 40 participants with eight consecutive observations per participant. Participant ordering and atlas correspondence should be verified before analysis.

## Methodological Considerations

Participant-level cross-validation is used to maintain separation between training and testing participants.

Dimensionality reduction, feature selection, and model selection should be performed within training folds to prevent information leakage.

The current implementation uses fixed model configurations. Nested cross-validation should be considered when performing hyperparameter optimization.

## Reproducibility and Limitations

This implementation is intended to facilitate methodological exploration, accessibility, and reuse of functional connectivity modeling approaches.

The software has not been validated to reproduce previous numerical research results. The current implementation does not provide permutation-based statistical inference. Such analyses require appropriate consideration of repeated measurements and exchangeability assumptions.

This software is intended for research purposes and is not designed for clinical decision-making.

## Data Availability

Clinical and neuroimaging datasets are not distributed with this repository. Synthetic data are used for software testing.

Users should use appropriately approved and deidentified datasets for their own analyses.
