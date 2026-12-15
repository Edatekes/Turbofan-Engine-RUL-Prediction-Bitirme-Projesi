from fd001_model_data import SEED
from sklearn.ensemble import GradientBoostingRegressor

FIXED = {
    "loss": "squared_error",
    "subsample": 1.0,
    "max_features": "sqrt",
    "n_iter_no_change": None,
    "random_state": SEED,
}


def build_model(params):
    return GradientBoostingRegressor(**FIXED, **params)
