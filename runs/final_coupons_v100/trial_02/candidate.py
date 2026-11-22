import json
from superagent.advanced_models import build_advanced
SPEC = json.loads('{"family": "catboost", "features": {"frequency": false, "interactions": [], "numeric_mode": "mixed"}, "id": "9c2d65a46d1f", "params": {"class_weight": "none", "depth": 4, "iterations": 800, "l2_leaf_reg": 20.0, "learning_rate": 0.05}}')
def make_model(X_train, modality, seed=3102, threads=4):
    return build_advanced(SPEC, modality, X_train, seed, threads)
