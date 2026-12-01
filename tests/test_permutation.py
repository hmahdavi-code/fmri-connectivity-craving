import numpy as np
from connectivity_pipeline import permute_subject_trajectories, grouped_oof_svr, extreme_svr_cv

def test_exchange_whole_subject_trajectories():
    y=np.array([1,2,3,4,5,6,7,8,10,20,30,40,50,60,70,80])
    g=np.repeat([0,1],8)
    p=permute_subject_trajectories(y,g,np.random.default_rng(4))
    assert any(np.array_equal(p[:8],a) for a in (y[:8],y[8:]))
    assert sorted(p.tolist())==sorted(y.tolist())

def test_incomplete_subject_rejected():
    try:permute_subject_trajectories(np.arange(7),np.array([0,0,0,1,1,1,1]),np.random.default_rng(1))
    except ValueError:pass
    else:raise AssertionError('Expected ValueError')

def test_oof_split_correct():
    rng=np.random.default_rng(2)
    X=rng.normal(size=(24,30)); y=np.tile([1.,4.,2.,3.],6)
    g=np.repeat(np.arange(6),4)
    pred,fold=grouped_oof_svr(X,y,g,3,params=dict(n_components=3,C=.1,epsilon=.01))
    assert len(pred)==24 and np.isfinite(pred).all()
    assert all(len(set(fold[g==v]))==1 for v in np.unique(g))
