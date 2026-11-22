import json
from superagent.advanced_models import build_advanced
SPEC = json.loads('{"family": "ensemble", "id": "498946ea5403", "members": [{"family": "catboost", "features": {"frequency": false, "interactions": [], "numeric_mode": "mixed"}, "id": "e99142c3d2dd", "params": {"class_weight": "none", "depth": 6, "iterations": 800, "l2_leaf_reg": 5.0, "learning_rate": 0.05}}, {"family": "random_forest", "features": {"frequency": true, "interactions": [[1, 2], [1, 12], [2, 12]], "numeric_mode": "mixed"}, "id": "8e2b25f11fcb", "params": {"class_weight": "none", "max_features": 0.6, "min_samples_leaf": 3, "n_estimators": 600}}], "voting": "soft", "weights": [1.0, 1.0]}')
def make_model(X_train, modality, seed=3102, threads=4):
    return build_advanced(SPEC, modality, X_train, seed, threads)
