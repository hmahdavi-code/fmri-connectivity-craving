"""CPDD-style extreme craving (1 vs 4) evaluation from linear SVR scores."""
import argparse
from pathlib import Path
import json
from connectivity_pipeline import read_data, extreme_svr_cv
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--data',default='data/processed');p.add_argument('--out',default='results')
p.add_argument('--folds',type=int,default=5)
a=p.parse_args()
X,y,groups=read_data(a.data)
metrics,preds=extreme_svr_cv(X,y,groups,n_folds=a.folds)
out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
preds.to_csv(out/'classification_oof_predictions.csv',index=False)
(out/'classification_metrics.json').write_text(json.dumps(metrics,indent=2))
print(metrics)
