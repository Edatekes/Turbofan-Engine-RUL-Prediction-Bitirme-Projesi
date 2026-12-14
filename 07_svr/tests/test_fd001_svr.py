import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from fd001_svr import build_model


def test_scaler_fits_training_only_and_prediction_does_not_change_it():
    x = np.array([[1., 20.], [2., 40.], [3., 60.], [4., 80.]])
    model = build_model({'C': 10., 'epsilon': 1.})
    model.fit(x, [4., 3., 2., 1.])
    scaler = model.named_steps['standardscaler']
    np.testing.assert_allclose(scaler.mean_, [2.5, 50.])
    np.testing.assert_allclose(scaler.var_, [1.25, 500.])
    before = scaler.mean_.copy(), scaler.var_.copy()
    model.predict(np.full((3, 2), 100000.))
    np.testing.assert_array_equal(scaler.mean_, before[0])
    np.testing.assert_array_equal(scaler.var_, before[1])
    assert scaler.n_samples_seen_ == 4
    assert model.named_steps['svr'].fit_status_ == 0
