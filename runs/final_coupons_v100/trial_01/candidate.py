import json
from superagent.advanced_models import build_advanced
SPEC = json.loads('{"family": "catboost", "features": {"frequency": false, "interactions": [], "numeric_mode": "mixed"}, "id": "e99142c3d2dd", "params": {"class_weight": "none", "depth": 6, "iterations": 800, "l2_leaf_reg": 5.0, "learning_rate": 0.05}}')
def make_model(X_train, modality, seed=3102, threads=4):
    return build_advanced(SPEC, modality, X_train, seed, threads)
