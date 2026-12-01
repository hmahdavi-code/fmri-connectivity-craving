"""Map group-fold fitted PCA + linear-SVR model coefficients to Brainnetome edges."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from connectivity_pipeline import (read_data,cpdd_svr,linear_connection_weights,N_ROIS)
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--data',default='data/processed');p.add_argument('--out',default='results')
p.add_argument('--folds',type=int,default=10)
p.add_argument('--components',type=int,default=100)
p.add_argument('--C',type=float,default=0.1)
p.add_argument('--epsilon',type=float,default=0.01)
p.add_argument('--top-k',type=int,default=200)
a=p.parse_args()
X,y,groups=read_data(a.data)
weights=[]
for tr,_ in GroupKFold(n_splits=min(a.folds,len(np.unique(groups)))).split(X,y,groups):
    model=cpdd_svr(n_components=min(a.components,len(tr)-1,X.shape[1]),C=a.C,epsilon=a.epsilon)
    model.fit(X[tr],y[tr]); weights.append(linear_connection_weights(model))
W=np.asarray(weights)
mask=np.zeros_like(W,dtype=bool)
for k in range(len(W)):
    selected=np.argpartition(np.abs(W[k]),-min(a.top_k,W.shape[1]))[-min(a.top_k,W.shape[1]):]
    mask[k,selected]=True
ii,jj=np.triu_indices(N_ROIS,1)
df=pd.DataFrame({'roi_i_zero_based':ii,'roi_j_zero_based':jj,
    'mean_weight':W.mean(axis=0),'mean_absolute_weight':np.abs(W).mean(axis=0),
    'top_k_frequency':mask.mean(axis=0),
    'positive_weight_frequency':(W>0).mean(axis=0)})
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
df.sort_values('mean_absolute_weight',ascending=False).to_csv(out/'svr_connection_stability.csv',index=False)
print('Saved edge-level descriptive weights; not edgewise p-values.')
