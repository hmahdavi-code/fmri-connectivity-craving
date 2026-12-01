from cpdd_model_comparison import MODEL_GRIDS, get_pipeline, stratified_rmse, feature_grid
import numpy as np

def test_models():
    assert set(MODEL_GRIDS)=={'LinearRegression','Ridge','Lasso','ElasticNet','RandomForest','XGBoost','SVR'}

def test_feature_methods():
    assert feature_grid('PCA',320)['pca__n_components']==[50,100,200,283]
    assert feature_grid('ANOVA',320)['anova__k']==[50,100,200,500]

def test_stratified():
    assert abs(stratified_rmse(np.array([1,1,4]),np.array([1,2,3]))-0.8535533905932737)<1e-8
