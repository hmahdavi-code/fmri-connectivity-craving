import numpy as np
from connectivity_pipeline import N_ROIS, N_EDGES, _matrices_to_features, regression_metrics,linear_connection_weights
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVR

def test_vectorization_shape_and_order():
    a=np.zeros((2,N_ROIS,N_ROIS),dtype='float32')
    a[:,0,1]=[.25,.75];a[:,1,0]=[.25,.75]
    x=_matrices_to_features(a,2)
    assert x.shape==(2,N_EDGES)
    assert np.allclose(x[:,0],[.25,.75])

def test_constant_predictions_do_not_crash():
    m=regression_metrics(np.array([1,2,3.]),np.array([2,2,2.]))
    assert np.isnan(m['pearson_r'])

def test_linear_weight_dimension():
    rng=np.random.default_rng(8)
    x=rng.normal(size=(32,40))
    model=Pipeline([('center',StandardScaler(with_std=False)),('pca',PCA(n_components=6)),('model',SVR(kernel='linear'))])
    model.fit(x,rng.normal(size=32))
    assert linear_connection_weights(model).shape==(40,)
