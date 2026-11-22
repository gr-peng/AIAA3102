import json
from superagent.advanced_models import build_advanced
SPEC = json.loads('{"family": "random_forest", "features": {"frequency": true, "interactions": [[1, 2], [1, 12], [2, 12]], "numeric_mode": "mixed"}, "id": "8e2b25f11fcb", "params": {"class_weight": "none", "max_features": 0.6, "min_samples_leaf": 3, "n_estimators": 600}}')
def make_model(X_train, modality, seed=3102, threads=4):
    return build_advanced(SPEC, modality, X_train, seed, threads)
