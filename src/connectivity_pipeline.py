"""Core methods for Brainnetome-246 functional-connectivity craving analyses."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import pearsonr
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.linear_model import Ridge, ElasticNet, LinearRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             mean_absolute_error, mean_squared_error, precision_score,
                             recall_score, roc_auc_score, r2_score)
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR, SVC

N_ROIS = 246
N_EDGES = N_ROIS * (N_ROIS - 1) // 2


def _matrices_to_features(value, n_samples):
    """Accept arrays (246,246,n) or (n,246,246); use upper triangle only."""
    a = np.asarray(value)
    if a.shape == (N_ROIS, N_ROIS, n_samples):
        a = np.moveaxis(a, 2, 0)
    elif a.shape != (n_samples, N_ROIS, N_ROIS):
        raise ValueError(f"Unrecognized matrix shape {a.shape}; expected 246x246x{n_samples} or inverse")
    if not np.isfinite(a).all():
        raise ValueError("Connectivity matrices contain non-finite entries")
    if not np.allclose(a, np.swapaxes(a, 1, 2), atol=1e-5):
        raise ValueError("Connectivity matrices must be symmetric")
    ii, jj = np.triu_indices(N_ROIS, 1)
    return np.asarray(a[:, ii, jj], dtype=np.float32)


def load_cpm_mat(path, samples_per_subject=8):
    """Load original Z_in, Z_out, b_in, b_out MATLAB data in a fixed order.

    The original notebooks assume consecutive blocks for each subject. This
    function checks that assumption's divisibility but cannot independently
    establish individual IDs; supplied group files are preferable when available.
    """
    m = loadmat(path)
    required = ("Z_in", "Z_out", "b_in", "b_out")
    missing = [k for k in required if k not in m]
    if missing:
        raise KeyError(f"Missing keys: {missing}")
    yi = np.asarray(m['b_in']).ravel().astype(float)
    yo = np.asarray(m['b_out']).ravel().astype(float)
    if len(yi) % samples_per_subject or len(yo) % samples_per_subject:
        raise ValueError("Observations not divisible by blocks/subject: provide explicit group IDs")
    xi = _matrices_to_features(m['Z_in'], len(yi))
    xo = _matrices_to_features(m['Z_out'], len(yo))
    if not np.isfinite(yi).all() or not np.isfinite(yo).all():
        raise ValueError("Craving labels contain missing/nonfinite values")
    gi = np.repeat(np.arange(len(yi)//samples_per_subject), samples_per_subject)
    go = np.repeat(np.arange(len(yo)//samples_per_subject), samples_per_subject)
    return xi, yi, gi, xo, yo, go


def read_data(root):
    root = Path(root)
    a = np.load(root/'X_development.npy')
    b = np.load(root/'y_development.npy').ravel()
    c = np.load(root/'groups_development.npy').ravel()
    if a.ndim != 2 or a.shape[1] != N_EDGES or len(a) != len(b) or len(b) != len(c):
        raise ValueError('Development arrays are misaligned or have unexpected shape')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Non-finite development values')
    return a, b, c


def _pc_options(n_training_subjects, n_training_rows):
    # Conservative components compatible with the smallest training fold.
    return [n for n in [10, 25, 50, 100] if n < n_training_rows]


def get_regression_models(n_training_rows):
    base = lambda reg: Pipeline([
        ('center', StandardScaler(with_std=False)),
        ('pca', PCA(svd_solver='randomized', random_state=42)),
        ('model', reg)])
    pcs = _pc_options(1, n_training_rows)
    return {
        'linear_pca': (base(LinearRegression()), {'pca__n_components': pcs}),
        'ridge_pca': (base(Ridge()), {'pca__n_components': pcs, 'model__alpha': [1.0, 10.0]}),
        'svr_pca': (base(SVR(kernel='linear')), {'pca__n_components': pcs,
                     'model__C': [0.1, 1.0], 'model__epsilon': [0.01, 0.1]}),
        'elasticnet_pca': (base(ElasticNet(max_iter=20000, random_state=42)),
                           {'pca__n_components': pcs, 'model__alpha': [0.1, 1.0],
                            'model__l1_ratio': [0.1, 0.5]}),
    }


def regression_metrics(y, pred):
    out = {'n': len(y), 'rmse': float(np.sqrt(mean_squared_error(y, pred))),
           'mae': float(mean_absolute_error(y, pred)), 'r2': float(r2_score(y, pred))}
    out['pearson_r'] = float(pearsonr(y, pred).statistic) if len(y)>2 and np.std(pred)>1e-12 and np.std(y)>1e-12 else np.nan
    return out


def nested_regression(X, y, groups, n_outer=5, n_inner=3):
    """All model selection, centering and PCA occur within training folds."""
    outer = GroupKFold(n_splits=min(n_outer, len(np.unique(groups))))
    allpred = []
    summaries = []
    for name, (base, params) in get_regression_models(len(y)).items():
        for fold, (train, valid) in enumerate(outer.split(X, y, groups), 1):
            g = groups[train]
            inner_splits = min(n_inner, len(np.unique(g)))
            # Bound component count by size of smallest inner-train subset.
            min_rows = min(len(it) for it, _ in GroupKFold(inner_splits).split(X[train], y[train], g))
            local_params = dict(params)
            local_params['pca__n_components'] = [v for v in params['pca__n_components'] if v < min_rows]
            if not local_params['pca__n_components']:
                raise ValueError('Insufficient samples for PCA: reduce n_components')
            search = GridSearchCV(base, local_params, scoring='neg_root_mean_squared_error',
                                  cv=GroupKFold(inner_splits), n_jobs=1, refit=True)
            search.fit(X[train], y[train], groups=g)
            pred = search.predict(X[valid])
            for idx, p in zip(valid, pred):
                allpred.append({'model': name, 'outer_fold': fold, 'row_index': int(idx),
                                'subject': str(groups[idx]), 'true': float(y[idx]), 'predicted': float(p)})
            summaries.append({'model': name, 'outer_fold': fold, **regression_metrics(y[valid], pred),
                              'best_parameters': json.dumps(search.best_params_)})
    return pd.DataFrame(summaries), pd.DataFrame(allpred)


def select_and_fit(X, y, groups, model='svr_pca', n_inner=5):
    base, params = get_regression_models(len(y))[model]
    k = min(n_inner, len(np.unique(groups)))
    min_rows = min(len(it) for it, _ in GroupKFold(k).split(X, y, groups))
    params['pca__n_components'] = [x for x in params['pca__n_components'] if x < min_rows]
    gs = GridSearchCV(base, params, scoring='neg_root_mean_squared_error',
                      cv=GroupKFold(k), n_jobs=1, refit=True)
    gs.fit(X, y, groups=groups)
    return gs


def linear_connection_weights(fitted_pipeline):
    """Weights for a fitted centered-PCA + linear regressor, in original edge order."""
    reg = fitted_pipeline.named_steps['model']
    if not hasattr(reg, 'coef_'):
        raise ValueError('This model does not provide linear coefficients')
    return fitted_pipeline.named_steps['pca'].components_.T @ np.asarray(reg.coef_).ravel()


def classification_metrics(y, score, pred):
    truth = (np.asarray(y) == 4).astype(int)
    out = {'n': len(y), 'accuracy': accuracy_score(truth, pred),
           'precision': precision_score(truth, pred, zero_division=0),
           'recall': recall_score(truth, pred, zero_division=0),
           'f1': f1_score(truth, pred, zero_division=0)}
    out['roc_auc'] = roc_auc_score(truth, score) if len(np.unique(truth))==2 else np.nan
    out['average_precision'] = average_precision_score(truth, score) if len(np.unique(truth))==2 else np.nan
    return out


def nested_extreme_classification(X, y, groups, n_outer=5, n_inner=3):
    keep = np.isin(y, [1, 4])
    X, y, groups = X[keep], y[keep], groups[keep]
    outer = GroupKFold(min(n_outer, len(np.unique(groups))))
    results, predictions = [], []
    for fold, (tr, va) in enumerate(outer.split(X, y, groups), 1):
        if len(np.unique(y[tr])) != 2:
            raise ValueError('Both classes must appear in every training fold')
        k = min(n_inner, len(np.unique(groups[tr])))
        min_rows = min(len(it) for it,_ in GroupKFold(k).split(X[tr], y[tr], groups[tr]))
        pcs = [n for n in [10,25,50,100] if n < min_rows]
        model = Pipeline([('center', StandardScaler(with_std=False)),
                          ('pca', PCA(svd_solver='randomized', random_state=42)),
                          ('svc', SVC(kernel='linear', class_weight='balanced'))])
        gs = GridSearchCV(model, {'pca__n_components': pcs, 'svc__C':[0.1,1.,10.]},
                          scoring='roc_auc', cv=GroupKFold(k), n_jobs=1)
        gs.fit(X[tr], (y[tr]==4).astype(int), groups=groups[tr])
        decision = gs.decision_function(X[va])
        predicted = (decision >= 0).astype(int)  # fixed training-derived boundary
        results.append({'fold':fold, **classification_metrics(y[va],decision,predicted),
                        'best_parameters':json.dumps(gs.best_params_)})
        for ind, score, p in zip(va,decision,predicted):
            predictions.append({'fold':fold, 'subject':str(groups[ind]), 'true':float(y[ind]),
                                'score':float(score), 'predicted_class':int(4 if p else 1)})
    return pd.DataFrame(results), pd.DataFrame(predictions)


# CPDD-style linear SVR configuration (from the permutation notebook).
def cpdd_svr(n_components=100, C=0.1, epsilon=0.01):
    return Pipeline([
        ('center', StandardScaler(with_std=False)),
        ('pca', PCA(n_components=n_components, svd_solver='randomized', random_state=42)),
        ('model', SVR(kernel='linear', C=C, epsilon=epsilon)),
    ])


def stratified_regression_metrics(y, predicted):
    """Macro-average error across craving levels present in an evaluation set."""
    levels = np.unique(y)
    errors = [y == level for level in levels]
    return {
        'stratified_rmse': float(np.mean([np.sqrt(mean_squared_error(y[k], predicted[k])) for k in errors])),
        'stratified_mae': float(np.mean([mean_absolute_error(y[k], predicted[k]) for k in errors])),
    }


def grouped_oof_svr(X, y, groups, n_folds=5, *, params=None):
    """Out-of-fold predictions; fixed configuration, never trains on test subjects."""
    n_folds = min(n_folds, np.unique(groups).size)
    if n_folds < 2:
        raise ValueError('At least two subjects required')
    params = params or dict(n_components=100, C=0.1, epsilon=0.01)
    prediction = np.empty(len(y), dtype=float)
    folds = np.empty(len(y), dtype=int)
    for fold, (train, valid) in enumerate(GroupKFold(n_folds).split(X, y, groups), 1):
        cfg = dict(params)
        cfg['n_components'] = min(int(cfg['n_components']), len(train)-1, X.shape[1])
        fitted = cpdd_svr(**cfg).fit(X[train], y[train])
        prediction[valid] = fitted.predict(X[valid])
        folds[valid] = fold
    return prediction, folds


def permute_subject_trajectories(y, groups, rng):
    """Exchange entire aligned rating sequences among subjects (equal-length only).

    For complete 8-block designs, this preserves each person's repeated-measures
    trajectory and block positions. Exchangeability across people is the null
    assumption. Use explicit original block-order metadata for incomplete designs.
    """
    subjects = np.unique(groups)
    indices = [np.flatnonzero(groups == sid) for sid in subjects]
    counts = [len(v) for v in indices]
    if len(set(counts)) != 1:
        raise ValueError('Subject trajectories must have equal lengths for this permutation null')
    source = rng.permutation(len(subjects))
    permuted = np.empty_like(y)
    for dest, donor in enumerate(source):
        permuted[indices[dest]] = y[indices[donor]]
    return permuted


def permutation_test_svr(X, y, groups, *, n_permutations=100, n_folds=5, seed=42,
                         params=None):
    """Group-CV, subject-trajectory permutation test with a fixed prespecified SVR.

    Compute ONE pooled out-of-fold statistic per permutation, not treat separate
    folds as independent draws. Returns metrics and plus-one empirical p values.
    """
    if n_permutations < 1:
        raise ValueError('n_permutations must be >= 1')
    real_pred, folds = grouped_oof_svr(X, y, groups, n_folds, params=params)
    real = {**regression_metrics(y, real_pred),
            **stratified_regression_metrics(y, real_pred)}
    rng = np.random.default_rng(seed)
    permutations = []
    for iteration in range(n_permutations):
        perm_y = permute_subject_trajectories(y, groups, rng)
        pred, _ = grouped_oof_svr(X, perm_y, groups, n_folds, params=params)
        permutations.append({'iteration': iteration + 1, **regression_metrics(perm_y, pred),
                             **stratified_regression_metrics(perm_y, pred)})
    table = pd.DataFrame(permutations)
    pvals = {}
    for metric in ['rmse','mae','stratified_rmse','stratified_mae','pearson_r','r2']:
        observed = real[metric]
        null = table[metric].to_numpy()
        null = null[np.isfinite(null)]
        if not np.isfinite(observed):
            pvals[metric] = np.nan
        elif metric.endswith('rmse') or metric.endswith('mae'):
            pvals[metric] = (1 + (null <= observed).sum()) / (1 + len(null))
        else:
            pvals[metric] = (1 + (null >= observed).sum()) / (1 + len(null))
    predictions = pd.DataFrame({'row_index': np.arange(len(y)), 'subject': groups,
                                'fold': folds, 'true': y, 'predicted': real_pred})
    return real, table, pvals, predictions


def extreme_svr_cv(X, y, groups, n_folds=5, threshold=2.5):
    """CPDD-style extreme level analysis: linear SVR scores classify 1 vs 4.

    Fixed midpoint avoids selecting a threshold on held-out labels.
    The model is fitted only on extreme labels and used as a *score*, not calibrated
    probability. For a clinical classifier use a dedicated classifier instead.
    """
    keep = np.isin(y, [1, 4]); X, y, groups = X[keep], y[keep], groups[keep]
    pred, folds = grouped_oof_svr(X,y,groups,n_folds)
    label = (pred >= threshold).astype(int)
    m = classification_metrics(y,pred,label)
    out = pd.DataFrame({'subject': groups, 'fold':folds, 'true':y,
                        'score':pred, 'predicted_class':np.where(label,4,1)})
    return m,out
