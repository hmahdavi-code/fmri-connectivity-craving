import numpy as np
from scipy.io import savemat
from src.brainnetome_connectivity import load_data, evaluate_regression, evaluate_classification

def test_load_and_evaluate(tmp_path):
    rng = np.random.default_rng(42)
    n = 40 * 8
    z = rng.normal(size=(246, 246, n)).astype("float32")
    z = (z + z.swapaxes(0, 1)) / 2
    y = np.tile([1, 4, 1, 4, 1, 4, 1, 4], 40)
    path = tmp_path / "synthetic.mat"
    savemat(path, {"Z_in": z, "b_in": y})
    X, labels, groups = load_data(path)
    assert X.shape == (320, 30135)
    assert len(np.unique(groups)) == 40
    assert np.isfinite(evaluate_regression(X, labels, groups, components=5)["rmse"])
    assert 0 <= evaluate_classification(X, labels, groups, components=5)["balanced_accuracy"] <= 1
