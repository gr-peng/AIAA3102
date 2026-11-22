import json
from superagent.advanced_models import build_advanced
SPEC = json.loads('{"family": "dummy", "features": {"frequency": false, "interactions": [], "numeric_mode": "mixed"}, "id": "ec5ac11e2d80", "params": {"class_weight": "none"}}')
def make_model(X_train, modality, seed=3102, threads=4):
    return build_advanced(SPEC, modality, X_train, seed, threads)
