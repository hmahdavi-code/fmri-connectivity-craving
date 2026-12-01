"""Full model comparison from connectivity(2).ipynb cells 4 (PCA) and 14 (ANOVA).
All seven estimators and the original hyperparameter candidates are retained.
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_regression
from sklearn.linear_model import LinearRegression, Lasso, Ridge, ElasticNet
from sklearn.metrics import mean_squared_error, mean_absolute_error, make_scorer
from sklearn.model_selection import GroupKFold, GridSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

# Original CPDD model families and grid values, see cell 4 / cell 14.
MODEL_GRIDS = {
    'LinearRegression': (LinearRegression(), {}),
    'ElasticNet': (ElasticNet(max_iter=20000, random_state=42),
                   {'reg__alpha':[0.01, 0.1, 0.5, 1.0], 'reg__l1_ratio':[0.1,0.5,0.9]}),
    'Lasso': (Lasso(max_iter=20000, random_state=42), {'reg__alpha':[0.1,0.5,0.9]}),
    'Ridge': (Ridge(), {'reg__alpha':[0.001,0.01,0.1,1.0,10.0]}),
    'RandomForest': (RandomForestRegressor(random_state=42,n_jobs=1),
                     {'reg__n_estimators':[50,100,150], 'reg__max_depth':[3,5,7], 'reg__min_samples_split':[2,10]}),
    'XGBoost': (XGBRegressor(random_state=42,n_jobs=1,objective='reg:squarederror',verbosity=0),
                {'reg__n_estimators':[50,100,150], 'reg__max_depth':[3,4,5], 'reg__learning_rate':[0.01,0.1,0.2]}),
    'SVR': (SVR(), {'reg__kernel':['linear','rbf'], 'reg__C':[0.1,1,10], 'reg__epsilon':[0.01,0.1,0.2]}),
}


def stratified_rmse(y_true,y_pred):
    """Original notebook metric: unweighted average RMSE over observed craving levels."""
    y_true=np.asarray(y_true); y_pred=np.asarray(y_pred)
    return float(np.mean([np.sqrt(mean_squared_error(y_true[y_true==level],y_pred[y_true==level]))
                          for level in np.unique(y_true)]))


def get_pipeline(method):
    if method=='PCA':
        return Pipeline([('scaler',StandardScaler(with_std=False)),
                         ('pca',PCA(svd_solver='randomized',random_state=42)),
                         ('reg',LinearRegression())])
    if method=='ANOVA':
        return Pipeline([('variance_threshold',VarianceThreshold(threshold=0.001)),
                         ('scaler',StandardScaler(with_std=False)),
                         ('anova',SelectKBest(score_func=f_regression)),
                         ('reg',LinearRegression())])
    raise ValueError(method)


def feature_grid(method, n_train, inner_folds=10, original=True):
    # Original PCA candidate 283 is too large for some grouped training folds.
    # Keep it whenever n_components is feasible; don't silently substitute values.
    if method=='PCA':
        vals=[50,100,200,283]
        return {'pca__n_components':[v for v in vals if v < n_train]}
    return {'anova__k':[50,100,200,500]}


def make_search(method, name, n_min_train, folds=10, n_jobs=1):
    model, params=MODEL_GRIDS[name]
    grid={**feature_grid(method,n_min_train),**params,'reg':[model]}
    if method=='PCA' and not grid['pca__n_components']:
        raise ValueError('No feasible PCA component count for this training fold')
    return GridSearchCV(get_pipeline(method),grid,cv=GroupKFold(n_splits=folds),
                        scoring=make_scorer(stratified_rmse,greater_is_better=False),
                        refit=True,n_jobs=n_jobs,return_train_score=False,error_score='raise')


def inner_min_rows(X,y,groups,folds):
    cv=GroupKFold(n_splits=folds)
    return min(len(tr) for tr,_ in cv.split(X,y,groups))


def safe_pearson(a,b):
    return float(pearsonr(a,b).statistic) if len(a)>2 and np.std(a)>1e-12 and np.std(b)>1e-12 else float('nan')


def compare_original_search(X,y,groups, methods=('PCA','ANOVA'),folds=10,n_jobs=1):
    """Original CPDD design: 10-fold GroupKFold GridSearch for each model.

    Scores come from search.cv_results_ (CV model selection); do not mistake
    them for unbiased nested CV performance.
    """
    min_rows=inner_min_rows(X,y,groups,folds)
    rows=[]
    for method in methods:
        for name in MODEL_GRIDS:
            print(f'Grid search: {method} / {name}',flush=True)
            search=make_search(method,name,min_rows,folds,n_jobs)
            search.fit(X,y,groups=groups)
            rows.append({'method':method,'model':name,
                         'best_mean_cv_stratified_rmse':-search.best_score_,
                         'best_cv_score_sd':float(search.cv_results_['std_test_score'][search.best_index_]),
                         'best_parameters':json.dumps({k:str(v) for k,v in search.best_params_.items()})})
    return pd.DataFrame(rows).sort_values('best_mean_cv_stratified_rmse')


def nested_one_model(X,y,groups,method,name,outer_folds=5,inner_folds=5,n_jobs=1):
    """Optional corrected independent outer-fold evaluation (same original grid)."""
    cv=GroupKFold(n_splits=outer_folds)
    foldrows=[]; preds=[]
    for fold,(tr,te) in enumerate(cv.split(X,y,groups),1):
        g=groups[tr]
        search=make_search(method,name,inner_min_rows(X[tr],y[tr],g,inner_folds),inner_folds,n_jobs)
        search.fit(X[tr],y[tr],groups=g)
        prediction=search.predict(X[te])
        foldrows.append({'fold':fold,'method':method,'model':name,
                         'rmse':float(np.sqrt(mean_squared_error(y[te],prediction))),
                         'stratified_rmse':stratified_rmse(y[te],prediction),
                         'mae':float(mean_absolute_error(y[te],prediction)),
                         'pearson_r':safe_pearson(y[te],prediction),
                         'best_parameters':json.dumps({k:str(v) for k,v in search.best_params_.items()})})
        preds.extend({'row_index':int(j),'subject':str(groups[j]),'fold':fold,
                      'true':float(y[j]),'predicted':float(p)} for j,p in zip(te,prediction))
    return pd.DataFrame(foldrows),pd.DataFrame(preds).sort_values('row_index')
