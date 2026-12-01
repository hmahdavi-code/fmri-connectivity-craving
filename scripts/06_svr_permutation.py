"""Subject-trajectory permutation testing for CPDD-style PCA + linear SVR."""
import argparse
import json
from pathlib import Path
from connectivity_pipeline import read_data,permutation_test_svr
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--data',default='data/processed')
p.add_argument('--out',default='results')
p.add_argument('--permutations',type=int,default=100)
p.add_argument('--folds',type=int,default=10)
p.add_argument('--components',type=int,default=100)
p.add_argument('--C',type=float,default=0.1)
p.add_argument('--epsilon',type=float,default=0.01)
p.add_argument('--seed',type=int,default=42)
a=p.parse_args()
X,y,groups=read_data(a.data)
params=dict(n_components=a.components,C=a.C,epsilon=a.epsilon)
observed,null,pvalues,predictions=permutation_test_svr(
    X,y,groups,n_permutations=a.permutations,n_folds=a.folds,
    seed=a.seed,params=params)
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
null.to_csv(out/'svr_permutation_null.csv',index=False)
predictions.to_csv(out/'svr_permutation_oof_predictions.csv',index=False)
summary=dict(configuration=params,folds=a.folds,permutations=a.permutations,
             observed=observed,empirical_pvalues=pvalues)
(out/'svr_permutation_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
