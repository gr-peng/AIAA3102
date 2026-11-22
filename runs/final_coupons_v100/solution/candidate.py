import json
from superagent.advanced_models import build_advanced
SPEC = json.loads('{"family": "ensemble", "id": "47a9c71ab710", "members": [{"family": "catboost", "features": {"frequency": true, "interactions": [[1, 2], [1, 12], [2, 12]], "numeric_mode": "categorical"}, "id": "cf5611bf643f", "params": {"class_weight": "none", "depth": 5, "iterations": 1000, "l2_leaf_reg": 10.0, "learning_rate": 0.03}}, {"family": "random_forest", "features": {"frequency": true, "interactions": [[1, 2], [1, 12], [2, 12]], "numeric_mode": "mixed"}, "id": "8e2b25f11fcb", "params": {"class_weight": "none", "max_features": 0.6, "min_samples_leaf": 3, "n_estimators": 600}}], "voting": "soft", "weights": [2.0, 1.0]}')
def make_model(X_train, modality, seed=3102, threads=4):
    return build_advanced(SPEC, modality, X_train, seed, threads)
