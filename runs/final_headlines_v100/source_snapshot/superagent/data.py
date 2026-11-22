"""Declarative data adapters. Development never opens designated test files."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def read_task(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    config["_base"] = str(path.parent)
    if config.get("metric") != "accuracy":
        raise ValueError("This version supports accuracy classification only")
    if config.get("format") not in {"csv", "npy"}:
        raise ValueError("Expected csv or npy format")
    return config


def split_paths(config, split):
    spec = config["splits"][split]
    keys = ["file"] if config["format"] == "csv" else ["features", "labels"]
    return [Path(config["_base"]) / spec[k] for k in keys if k in spec]


def load_split(config, split, *, final_evaluation=False, labels=True):
    if split == "test" and not final_evaluation:
        raise ValueError("Test access requires the final evaluation phase")
    paths = split_paths(config, split)
    if config["format"] == "csv":
        features = config["features"]
        columns = features + ([config["target"]] if labels else [])
        frame = pd.read_csv(paths[0], usecols=columns)
        X = frame[features].to_numpy()
        y = frame[config["target"]].to_numpy() if labels else None
    else:
        # The released categorical .npy files require pickle. Only use trusted files.
        X = np.load(paths[0], allow_pickle=config.get("allow_pickle", False))
        y = np.load(paths[1], allow_pickle=False) if labels else None
    if len(X) == 0 or (y is not None and (y.ndim != 1 or len(X) != len(y))):
        raise ValueError("Empty data or inconsistent feature/label dimensions")
    if y is not None and pd.isna(y).any():
        raise ValueError("Missing labels")
    return X, y


def profile(X, y, config):
    """Only task semantics and aggregate TRAIN statistics reach the planner."""
    modality = config.get("modality", "auto")
    if modality == "auto":
        if X.ndim in {3, 4}:
            modality = "image"
        elif X.ndim == 2:
            lengths = [np.mean([len(str(v)) for v in X[:500, j]])
                       for j in range(X.shape[1])]
            modality = "text" if max(lengths) > 45 else "tabular"
        else:
            raise ValueError("Specify a supported modality for these dimensions")
    if modality not in {"tabular", "text", "text_pair", "image"}:
        raise ValueError("Unsupported modality")
    if modality != "image" and X.ndim != 2:
        raise ValueError("Tabular/text inputs must be two-dimensional")
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        raise ValueError("Training needs at least two classes")
    if modality == "text_pair" and (X.shape[1] != 2 or set(classes) != {0, 1}):
        raise ValueError("Pairwise preference requires two text fields and labels 0/1")
    return {"modality": modality, "shape": list(X.shape),
            "class_counts": {str(c): int(n) for c, n in zip(classes, counts)},
            "majority_accuracy": float(max(counts) / len(y)),
            "missing_fraction": float(np.asarray(pd.isna(X)).mean()),
            "objective": "maximize validation accuracy",
            "pair_semantics": "1 means first text preferred" if modality == "text_pair" else None}
