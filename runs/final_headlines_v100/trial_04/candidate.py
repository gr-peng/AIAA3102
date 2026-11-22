import json
from superagent.advanced_models import build_advanced
SPEC = json.loads('{"family": "ensemble", "id": "3b63af40d41e", "members": [{"family": "svm", "features": {"char_max": 5, "char_min": 3, "char_weight": 1.0, "max_features": 60000, "min_df": 2, "nb_weight": false, "style_weight": 0.1, "vectorizer": "both", "word_ngram": 2}, "id": "2f48f63574d3", "params": {"C": 0.1, "class_weight": "none"}}, {"family": "logistic", "features": {"char_max": 5, "char_min": 3, "char_weight": 1.0, "max_features": 60000, "min_df": 2, "nb_weight": false, "style_weight": 0.1, "vectorizer": "both", "word_ngram": 2}, "id": "fd0a5e981c83", "params": {"C": 0.1, "class_weight": "none"}}], "voting": "soft", "weights": [1.5, 1.0]}')
def make_model(X_train, modality, seed=3102, threads=4):
    return build_advanced(SPEC, modality, X_train, seed, threads)
