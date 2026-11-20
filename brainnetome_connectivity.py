"""Cleaned, illustrative analysis based on the uploaded 246-ROI notebooks.

Not a reproduction of published results. Requires authorized local input data.
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_squared_error, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GridSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

N_ROIS = 246

def load_data(path, matrix_key="Z_in", target_key="b_in", n_rois=N_ROIS,
              n_subjects=40, blocks_per_subject=8):
    """Read the MATLAB array layout used in the source notebooks.

    Expected matrix array has dimensions (ROI, ROI, sample) after conversion.
    Does not establish atlas provenance: verify the MAT file was generated
    from Brainnetome before describing it as Brainnetome data.
    """
    data = loadmat(path)
    arr = np.asarray(data[matrix_key])
    if arr.ndim != 3:
        raise ValueError(f"{matrix_key}: expected 3D array, got {arr.shape}")
    # Source notebook used .T then moveaxis(0,2), equivalent to swapping axes 0 and 1.
    arr = np.swapaxes(arr, 0, 1)
    if arr.shape[:2] != (n_rois, n_rois):
        raise ValueError(f"Expected {n_rois}x{n_rois} matrices, got {arr.shape}")
    y = np.asarray(data[target_key]).reshape(-1)
    n_samples = arr.shape[2]
    if n_samples != len(y) or n_samples != n_subjects * blocks_per_subject:
        raise ValueError("Sample count differs from targets or subject grouping assumptions.")
    if not np.isfinite(arr).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite values in input.")
    upper = np.triu_indices(n_rois, k=1)
    X = arr[upper[0], upper[1], :].T
    groups = np.repeat(np.arange(n_subjects), blocks_per_subject)
    return X, y, groups

def regression_pipeline(method="pca", n_components=30):
    if method == "pca":
        return Pipeline([("scale", StandardScaler()), ("reduce", PCA(n_components=n_components)),
                         ("model", Ridge(alpha=1.0))])
    if method == "anova":
        return Pipeline([("scale", StandardScaler()),
                         ("reduce", SelectKBest(f_regression, k=n_components)),
                         ("model", Ridge(alpha=1.0))])
    raise ValueError("method must be pca or anova")

def evaluate_regression(X, y, groups, method="pca", n_splits=5, components=30):
    """Participant-held-out predictions; all transforms fitted within each fold."""
    cv = GroupKFold(n_splits=n_splits)
    model = regression_pipeline(method, components)
    pred = cross_val_predict(model, X, y, groups=groups, cv=cv)
    r = pearsonr(y, pred).statistic if np.std(pred) and np.std(y) else np.nan
    return {"rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "pearson_r": float(r), "predictions": pred}

def classification_pipeline(n_components=30):
    return Pipeline([("scale", StandardScaler()),
                     ("pca", PCA(n_components=n_components)),
                     ("svc", SVC(kernel="linear", C=1, class_weight="balanced"))])

def evaluate_classification(X, y, groups, n_splits=5, components=30):
    """Only label levels 1 and 4; participant-held-out classification."""
    selected = np.isin(y, [1, 4])
    X, y, groups = X[selected], y[selected], groups[selected]
    if len(np.unique(y)) != 2:
        raise ValueError("Need both labels 1 and 4.")
    pred = cross_val_predict(classification_pipeline(components), X, y,
                             groups=groups, cv=GroupKFold(n_splits=n_splits))
    return {"balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "n_samples": int(len(y))}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mat", type=Path, required=True)
    parser.add_argument("--task", choices=["regression", "classification"], default="regression")
    parser.add_argument("--method", choices=["pca", "anova"], default="pca")
    parser.add_argument("--components", type=int, default=30)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    X, y, groups = load_data(args.mat)
    if args.task == "regression":
        result = evaluate_regression(X, y, groups, args.method, args.folds, args.components)
        result.pop("predictions")
    else:
        result = evaluate_classification(X, y, groups, args.folds, args.components)
    for key, value in result.items():
        print(f"{key}: {value}")

if __name__ == "__main__":
    main()
