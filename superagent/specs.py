"""Validated experiment language: synthesized plans, not task-specific scripts."""
import hashlib
import json
import math


PARAMS = {
    "catboost": {"iterations": (100, 1800, 800, int), "depth": (3, 10, 6, int),
                 "learning_rate": (0.01, 0.3, 0.05, float), "l2_leaf_reg": (0.1, 40, 5.0, float)},
    "extra_trees": {"n_estimators": (100, 800, 400, int), "min_samples_leaf": (1, 30, 2, int),
                    "max_features": (0.2, 1.0, 1.0, float)},
    "random_forest": {"n_estimators": (100, 800, 400, int), "min_samples_leaf": (1, 30, 2, int),
                      "max_features": (0.2, 1.0, 0.7, float)},
    "logistic": {"C": (0.001, 100, 1.0, float)},
    "svm": {"C": (0.001, 100, 0.1, float)},
    "dummy": {},
}
TEXT = {"min_df": (1, 10, 2, int), "max_features": (2000, 150000, 60000, int),
        "word_ngram": (1, 3, 2, int), "char_min": (2, 4, 3, int),
        "char_max": (3, 6, 5, int), "style_weight": (0, 2, 0.1, float),
        "char_weight": (0.1, 3, 1.0, float)}


def bounded(value, rule, key):
    low, high, default, kind = rule
    value = default if value is None else value
    if type(value) not in {int, float} or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{key} must be in [{low}, {high}]")
    if kind is int and int(value) != value:
        raise ValueError(f"{key} must be integral")
    return kind(value)


def signature(spec):
    content = {k: v for k, v in spec.items() if k != "id"}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()[:12]


def validate_spec(raw, modality, n_features=None, *, nested=False):
    if not isinstance(raw, dict) or set(raw) - {"id", "family", "params", "features", "members", "weights", "voting"}:
        raise ValueError("Invalid experiment fields")
    family = raw.get("family")
    if family == "ensemble":
        if set(raw) & {"params", "features"}:
            raise ValueError("Ensemble parameters belong inside its member specs")
        if nested or not 2 <= len(raw.get("members", [])) <= 3:
            raise ValueError("Ensembles require 2–3 non-ensemble members")
        members = [validate_spec(m, modality, n_features, nested=True) for m in raw["members"]]
        if len({m["id"] for m in members}) != len(members):
            raise ValueError("Duplicate ensemble members")
        weights = raw.get("weights", [1.0] * len(members))
        if len(weights) != len(members):
            raise ValueError("One weight per member required")
        weights = [bounded(w, (0.1, 5, 1, float), "weight") for w in weights]
        voting = raw.get("voting", "soft")
        if voting not in {"soft", "hard"}:
            raise ValueError("Expected hard or soft voting")
        spec = {"family": family, "members": members, "weights": weights, "voting": voting}
    else:
        if set(raw) & {"members", "weights", "voting"}:
            raise ValueError("Member/voting fields require an ensemble")
        allowed = {"tabular": {"dummy", "catboost", "extra_trees", "random_forest", "logistic", "svm"},
                   "image": {"dummy", "extra_trees", "random_forest", "logistic", "svm"},
                   "text": {"dummy", "logistic", "svm"}, "text_pair": {"dummy", "logistic", "svm"}}[modality]
        if family not in allowed:
            raise ValueError(f"Unsupported family {family} for {modality}")
        params = raw.get("params", {})
        if not isinstance(params, dict) or set(params) - (set(PARAMS[family]) | {"class_weight"}):
            raise ValueError("Unsupported model parameter")
        cleaned = {k: bounded(params.get(k), r, k) for k, r in PARAMS[family].items()}
        class_weight = params.get("class_weight", "none")
        if class_weight not in {"none", "balanced"}:
            raise ValueError("Unsupported class weighting")
        cleaned["class_weight"] = class_weight
        features = raw.get("features", {})
        if not isinstance(features, dict):
            raise ValueError("Features must be an object")
        if modality == "tabular":
            if set(features) - {"numeric_mode", "frequency", "interactions"}:
                raise ValueError("Unsupported tabular recipe")
            mode = features.get("numeric_mode", "mixed")
            freq = features.get("frequency", False)
            pairs = features.get("interactions", [])
            if mode not in {"mixed", "categorical"} or type(freq) is not bool or not isinstance(pairs, list) or len(pairs) > 12:
                raise ValueError("Invalid tabular features")
            canon = []
            for pair in pairs:
                if not isinstance(pair, list) or len(pair) != 2 or any(type(i) is not int or i < 0 or (n_features is not None and i >= n_features) for i in pair) or pair[0] == pair[1]:
                    raise ValueError("Interaction needs two distinct in-range column indices")
                canon.append(sorted(pair))
            features = {"numeric_mode": mode, "frequency": freq, "interactions": sorted({tuple(p) for p in canon})}
            features["interactions"] = [list(p) for p in features["interactions"]]
        elif modality in {"text", "text_pair"}:
            if set(features) - (set(TEXT) | {"vectorizer", "nb_weight"}):
                raise ValueError("Unsupported text recipe")
            f = {k: bounded(features.get(k), r, k) for k, r in TEXT.items()}
            f["vectorizer"] = features.get("vectorizer", "both")
            f["nb_weight"] = features.get("nb_weight", False)
            if f["vectorizer"] not in {"word", "char", "both"} or type(f["nb_weight"]) is not bool or f["char_min"] > f["char_max"]:
                raise ValueError("Invalid text recipe")
            if f["nb_weight"] and modality != "text_pair":
                raise ValueError("NB difference weighting requires binary preference semantics")
            features = f
        else:
            if set(features) - {"size", "hog", "histograms"}:
                raise ValueError("Unsupported image recipe")
            features = {"size": bounded(features.get("size"), (8, 32, 16, int), "size"),
                        "hog": features.get("hog", True), "histograms": features.get("histograms", True)}
            if any(type(features[k]) is not bool for k in ["hog", "histograms"]):
                raise ValueError("Image feature flags must be booleans")
        spec = {"family": family, "params": cleaned, "features": features}
    spec["id"] = signature(spec)
    return spec


def search_space(modality):
    families = {"tabular": ["catboost", "extra_trees", "random_forest", "logistic", "svm"],
                "image": ["extra_trees", "random_forest", "logistic", "svm"],
                "text": ["logistic", "svm"], "text_pair": ["logistic", "svm"]}[modality]
    rules = {f: {k: [r[0], r[1], r[2]] for k, r in PARAMS[f].items()} for f in families}
    return {"parameter_ranges_min_max_default": rules, "class_weight": ["none", "balanced"],
            "feature_contract": {
                "tabular": {"numeric_mode": ["mixed", "categorical"], "frequency": "bool: train-only frequency encoding", "interactions": "up to 12 pairs of column indices, e.g. [[0,2],[3,5]]"},
                "text": {**{k: list(v[:3]) for k, v in TEXT.items()}, "vectorizer": ["word", "char", "both"], "nb_weight": "false; true only for text_pair"},
                "image": {"size": [8, 32], "hog": "bool", "histograms": "bool"}
            }["text" if modality == "text_pair" else modality],
            "ensemble": "family=ensemble, member_ids=[2 or 3 distinct successful base IDs] or members=[complete specs], weights=[0.1..5], voting=soft|hard; no nesting"}


def seed_specs(modality, n_features):
    if modality == "tabular":
        raw = [{"family": "catboost", "params": {"iterations": 1000, "depth": 7}},
               {"family": "catboost", "params": {"iterations": 1400, "depth": 8}, "features": {"frequency": True}},
               {"family": "extra_trees"}, {"family": "logistic"}]
    elif modality in {"text", "text_pair"}:
        raw = [{"family": "svm", "params": {"C": c}, "features": {"vectorizer": "both", "nb_weight": nb}}
               for nb in ([False, True] if modality == "text_pair" else [False]) for c in [0.1, 0.5, 1.0]]
        raw += [{"family": "logistic", "params": {"C": 1}, "features": {"vectorizer": "word"}}]
    else:
        raw = [{"family": "svm", "params": {"C": c}, "features": {"hog": h}} for h in [True, False] for c in [0.01, 0.1]]
        raw += [{"family": "extra_trees"}]
    return [validate_spec(r, modality, n_features) for r in raw]
