"""Convert the original MATLAB connectivity dataset to aligned NumPy arrays."""
import argparse
from pathlib import Path
import numpy as np
from connectivity_pipeline import load_cpm_mat

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--mat', required=True, help='Path to data_CPM_block.mat (not distributed)')
p.add_argument('--output', default='data/processed')
p.add_argument('--blocks-per-subject', type=int, default=8)
a = p.parse_args()
out = Path(a.output); out.mkdir(parents=True,exist_ok=True)
xi,yi,gi,xo,yo,go = load_cpm_mat(a.mat, a.blocks_per_subject)
for k,v in dict(X_development=xi,y_development=yi,groups_development=gi,
                X_heldout=xo,y_heldout=yo,groups_heldout=go).items():
    np.save(out/(k+'.npy'),v)
print('Development:',xi.shape, 'subjects:',len(np.unique(gi)))
print('Held-out:',xo.shape, 'subjects:',len(np.unique(go)))
print('Saved:',out)
