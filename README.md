# Functional Connectivity–Informed Craving Prediction

**Machine-learning analysis of fMRI drug cue reactivity in methamphetamine use disorder**  
Presented at **CPDD 2025**: *Functional Connectivity-Informed Prediction of Craving Using Machine Learning in Methamphetamine Use Disorder*.

## Overview

This Python project examines whether functional connectivity patterns can predict subjective craving ratings during a drug cue-reactivity task. It implements feature preparation, regression-model comparison, craving-level classification, permutation testing, and interpretable connectivity-weight summaries.

The analysis starts from previously computed **Brainnetome atlas connectivity matrices (246 regions)**. For each observation, the upper triangle of its symmetric 246 × 246 matrix yields **30,135 unique connectivity features**. The outcome is a subjective craving rating on a **1–4 scale**.

The code operates on precomputed functional connectivity features; it does not generate connectivity matrices from raw fMRI images.

## Analysis workflow

| Step | Script | Analysis |
|---|---|---|
| 1 | `scripts/01_prepare_data.py` | Load MATLAB connectivity arrays and extract unique ROI-to-ROI connections |
| 2 | `scripts/02_regression_cv.py` | Compare regression models using participant-grouped GridSearchCV |
| 3 | `scripts/03_classification_cv.py` | Distinguish craving levels 1 and 4 |
| 4 | `scripts/04_fit_and_export_weights.py` | Fit PCA + linear SVR and export connectivity weights |
| 5 | `scripts/05_heldout_evaluation.py` | Evaluate a finalized model on the held-out participant set |
| 6 | `scripts/06_svr_permutation.py` | Compare observed PCA + SVR prediction with a permutation null |
| 7 | `scripts/07_plot_permutation.py` | Produce permutation-test plots |
| 8 | `scripts/08_connection_stability.py` | Summarize connection-weight stability across participant-grouped folds |

## Regression models and feature selection

The comparison includes all seven regression model families:

1. Linear Regression
2. Ridge Regression
3. Lasso Regression
4. Elastic Net
5. Random Forest Regression
6. XGBoost Regression
7. Support Vector Regression (linear and RBF kernels)

Two feature-reduction approaches are compared:

- **Principal component analysis (PCA)** with candidate dimensions 50, 100, 200, and 283 when feasible within training folds.
- **Variance thresholding followed by univariate ANOVA feature selection**, retaining 50, 100, 200, or 500 connectivity features.

Model and hyperparameter selection use **GridSearchCV** with **participant-grouped folds**. The selection score is the mean of the root-mean-squared errors computed separately within each observed craving level (*stratified RMSE*), with equal weight across levels.

### Primary SVR analysis

The connectivity permutation analysis uses **PCA (100 components) + linear SVR** with `C=0.1` and `epsilon=0.01`, using participant-grouped 10-fold cross-validation. The model-fitting scripts export interpretable linear connectivity weights; these are *model coefficients*, not evidence of edge-wise significance or causal effects.

## Installation

Requires Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
```

## Run the pipeline

Execute the commands from the project root, in order. The first command expects the MATLAB file `data_CPM_block.mat` containing `Z_in`, `Z_out`, `b_in`, and `b_out`. For participant-grouped evaluation, confirm that each participant's eight blocks are stored consecutively, as expected by the loader.

```bash
# 1. Prepare connectivity features
python scripts/01_prepare_data.py --mat "/path/to/data_CPM_block.mat"

# 2. Compare all seven regression models with PCA and ANOVA
python scripts/02_regression_cv.py --folds 10 --methods PCA ANOVA

# 3. Classify extreme craving ratings (1 versus 4)
python scripts/03_classification_cv.py

# 4. Fit PCA + linear SVR and export connectivity weights
python scripts/04_fit_and_export_weights.py --method PCA --model SVR

# 5. Fixed-model permutation test and plots
python scripts/06_svr_permutation.py --folds 10 --permutations 100
python scripts/07_plot_permutation.py

# 6. Summarize edge-weight stability
python scripts/08_connection_stability.py
```

After model selection is finalized, the reserved participant set can be evaluated separately:

```bash
python scripts/05_heldout_evaluation.py --evaluate
```

An optional **nested participant-grouped cross-validation** assessment is available for an additional, more conservative evaluation of a selected model:

```bash
python scripts/02_regression_cv.py --folds 10 --nested \
  --selected-method PCA --selected-model SVR
```

Nested cross-validation is an additional evaluation option, not a requirement for the main model-comparison workflow. Feature scaling and feature selection occur within training folds to avoid information leakage. The permutation routine preserves the within-participant ordering of craving observations when generating the null distribution.

## Code organization

- `scripts/`: numbered entry points for each analysis stage
- `src/`: shared connectivity utilities, model grids, cross-validation, and scoring functions
- `tests/`: automated checks for feature extraction and analysis behavior
- `requirements.txt`: Python dependencies

## Research context

**Poster:** *Functional Connectivity-Informed Prediction of Craving Using Machine Learning in Methamphetamine Use Disorder*, CPDD 2025.  
**Authors:** Hajar Mahdavi-Doost, Kelvin O. Lim, Monica Luciana, Hamed Ekhtiari.

**Related clinical study:** Ekhtiari H. et al. *Transcranial direct current stimulation to modulate fMRI drug cue reactivity in methamphetamine users: A randomized clinical trial*. *Human Brain Mapping* (2022). https://doi.org/10.1002/hbm.26007
