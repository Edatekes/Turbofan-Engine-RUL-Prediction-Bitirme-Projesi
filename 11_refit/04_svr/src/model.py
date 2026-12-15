from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

FIXED = {
    "kernel": "rbf",
    "gamma": "scale",
    "tol": 0.001,
    "cache_size": 512,
    "max_iter": -1,
    "shrinking": True,
}


def build_model(params):
    return make_pipeline(StandardScaler(), SVR(**FIXED, **params))
