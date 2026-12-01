"""Plot pooled out-of-fold SVR scores versus subject-trajectory permutation null."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--out',default='results');a=p.parse_args()
out=Path(a.out)
null=pd.read_csv(out/'svr_permutation_null.csv')
summary=json.loads((out/'svr_permutation_summary.json').read_text())
for metric in ('rmse','mae','pearson_r','stratified_rmse'):
    fig,ax=plt.subplots(figsize=(7,4))
    ax.hist(null[metric].dropna(),bins=20,edgecolor='black',alpha=0.75)
    ax.axvline(summary['observed'][metric],lw=2,label='Observed CV')
    ax.set(xlabel=metric,ylabel='Permutations',title=f'SVR group-CV permutation: {metric}')
    ax.legend();fig.tight_layout()
    fig.savefig(out/f'permutation_{metric}.png',dpi=180)
    plt.close(fig)
print('Saved permutation plots to',out)
