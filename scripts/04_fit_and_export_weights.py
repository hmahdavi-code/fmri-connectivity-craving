"""Fit selected model with the original CPDD grid, and export PCA linear-SVR connection weights."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from connectivity_pipeline import read_data, N_ROIS
from cpdd_model_comparison import make_search, inner_min_rows, MODEL_GRIDS

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--data', default='data/processed')
p.add_argument('--out', default='results')
p.add_argument('--model', default='SVR', choices=list(MODEL_GRIDS))
p.add_argument('--method', default='PCA', choices=['PCA','ANOVA'])
p.add_argument('--folds', default=10, type=int)
p.add_argument('--jobs', default=1, type=int)
a=p.parse_args()
X,y,groups=read_data(a.data)
search=make_search(a.method,a.model,inner_min_rows(X,y,groups,a.folds),a.folds,a.jobs)
search.fit(X,y,groups=groups)
out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
joblib.dump(search.best_estimator_,out/'final_development_model.joblib')
settings={'method':a.method,'model':a.model,'best_cv_stratified_rmse':-float(search.best_score_),
          'best_params':{k:str(v) for k,v in search.best_params_.items()}}
(out/'selected_parameters.json').write_text(json.dumps(settings,indent=2))
print('Selected model:',settings)
if a.method=='PCA' and a.model=='SVR' and search.best_estimator_.named_steps['reg'].kernel=='linear':
    fitted=search.best_estimator_
    weights=fitted.named_steps['pca'].components_.T @ np.asarray(fitted.named_steps['reg'].coef_).ravel()
    ii,jj=np.triu_indices(N_ROIS,1)
    pd.DataFrame({'roi_i_zero_based':ii,'roi_j_zero_based':jj,
                  'weight':weights,'abs_weight':np.abs(weights)}).sort_values('abs_weight',ascending=False).to_csv(out/'connection_weights.csv',index=False)
    print('Exported linear PCA-SVR connection weights.')
else:
    print('Coefficient export skipped: linear PCA-SVR weights not applicable to the chosen model.')
