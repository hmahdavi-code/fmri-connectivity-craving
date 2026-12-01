"""CPDD full grid search: PCA and ANOVA x all seven original models.
The optional --nested stage provides separate outer-fold evaluation for one selected model.
"""
import argparse
from pathlib import Path
import json
from connectivity_pipeline import read_data
from cpdd_model_comparison import compare_original_search, nested_one_model, MODEL_GRIDS
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--data',default='data/processed')
p.add_argument('--out',default='results')
p.add_argument('--folds',type=int,default=10)
p.add_argument('--jobs',type=int,default=1)
p.add_argument('--methods',nargs='+',choices=['PCA','ANOVA'],default=['PCA','ANOVA'])
p.add_argument('--nested',action='store_true')
p.add_argument('--selected-method',choices=['PCA','ANOVA'],default='PCA')
p.add_argument('--selected-model',choices=list(MODEL_GRIDS),default='SVR')
p.add_argument('--outer-folds',type=int,default=5)
p.add_argument('--inner-folds',type=int,default=5)
a=p.parse_args()
X,y,groups=read_data(a.data)
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
comparison=compare_original_search(X,y,groups,methods=a.methods,folds=a.folds,n_jobs=a.jobs)
comparison.to_csv(out/'cpdd_full_gridsearch_comparison.csv',index=False)
print(comparison.to_string(index=False))
if a.nested:
    folds,pred=nested_one_model(X,y,groups,a.selected_method,a.selected_model,a.outer_folds,a.inner_folds,a.jobs)
    folds.to_csv(out/'cpdd_nested_selected_model_folds.csv',index=False)
    pred.to_csv(out/'cpdd_nested_selected_model_predictions.csv',index=False)
    print('Separate outer-CV performance:\n',folds[['rmse','mae','pearson_r']].mean())
