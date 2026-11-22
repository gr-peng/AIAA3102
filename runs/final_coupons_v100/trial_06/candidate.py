import json
from superagent.advanced_models import build_advanced
SPEC = json.loads('{"family": "ensemble", "id": "42f00d12ab57", "members": [{"family": "catboost", "features": {"frequency": true, "interactions": [[1, 2], [1, 12], [2, 12]], "numeric_mode": "categorical"}, "id": "cf5611bf643f", "params": {"class_weight": "none", "depth": 5, "iterations": 1000, "l2_leaf_reg": 10.0, "learning_rate": 0.03}}, {"family": "catboost", "features": {"frequency": false, "interactions": [], "numeric_mode": "mixed"}, "id": "e99142c3d2dd", "params": {"class_weight": "none", "depth": 6, "iterations": 800, "l2_leaf_reg": 5.0, "learning_rate": 0.05}}], "voting": "soft", "weights": [2.0, 1.0]}')
def make_model(X_train, modality, seed=3102, threads=4):
    return build_advanced(SPEC, modality, X_train, seed, threads)
