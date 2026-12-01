"""One-time held-out evaluation of the development-fitted model."""
import argparse
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from connectivity_pipeline import regression_metrics
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--data',default='data/processed');p.add_argument('--out',default='results')
p.add_argument('--evaluate',action='store_true',help='Explicitly request final held-out evaluation')
a=p.parse_args()
if not a.evaluate:
    p.error('Supply --evaluate only after finalizing the model and evaluation plan')
root=Path(a.data); out=Path(a.out); out.mkdir(exist_ok=True,parents=True)
model=joblib.load(out/'final_development_model.joblib')
X=np.load(root/'X_heldout.npy'); y=np.load(root/'y_heldout.npy').ravel();groups=np.load(root/'groups_heldout.npy').ravel()
pred=model.predict(X)
pd.DataFrame({'subject':groups,'true':y,'predicted':pred}).to_csv(out/'heldout_predictions.csv',index=False)
metrics=regression_metrics(y,pred)
(out/'heldout_metrics.json').write_text(json.dumps(metrics,indent=2))
print(metrics)
