"""Isolated experiment/refit/confirmation worker for the research controller."""
import time

import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold

from .advanced_models import build_advanced
from .audit import write_json
from .data import load_split, read_task, profile
from .diagnostics import diagnostics, fold_group_keys
from .specs import validate_spec


def save_predictions(path, values):
    """Store scalar class labels without requiring pickle on reload."""
    array = np.asarray(values).reshape(-1)
    if array.dtype.kind == "O":
        array = np.asarray(array.tolist())
    if array.dtype.kind == "O":
        raise ValueError("Predicted labels must be scalar strings or numbers")
    np.save(path, array, allow_pickle=False)


def execute(args):
    import json
    from pathlib import Path
    config = read_task(args.task)
    X, y = load_split(config, "train")
    modality = profile(X, y, config)["modality"]
    spec = validate_spec(json.loads(Path(args.spec).read_text()), modality, X.shape[1])
    out = Path(args.output)
    start = time.monotonic()
    if args.mode == "cv":
        groups = fold_group_keys(X, modality)
        if len(set(groups)) < len(groups):
            splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
            splits = splitter.split(X, y, groups)
            method = ("stratified_group_kfold_unordered_pairs" if modality == "text_pair"
                      else "stratified_group_kfold_exact_feature_rows")
        else:
            splits = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed).split(X, y)
            method = "stratified_kfold"
        scores = []
        oof = np.empty_like(y)
        for fold, (train, valid) in enumerate(splits):
            model = build_advanced(spec, modality, X[train], args.seed + fold, args.threads)
            model.fit(X[train], y[train])
            pred = np.asarray(model.predict(X[valid])).reshape(-1); oof[valid] = pred
            scores.append(float(accuracy_score(y[valid], pred)))
        save_predictions(out / "oof_predictions.npy", oof)
        result = {"status": "ok", "cv_mean": float(np.mean(scores)), "cv_std": float(np.std(scores)),
                  "fold_scores": scores, "method": method, "training_rows_only": True}
    else:
        Xv, yv = load_split(config, "val")
        if args.mode == "refit":
            X, y = np.concatenate([X, Xv]), np.concatenate([y, yv])
        model = build_advanced(spec, modality, X, args.seed, args.threads)
        model.fit(X, y)
        joblib.dump(model, out / "model.joblib", compress=3)
        result = {"status": "ok"}
        if args.mode == "trial":
            result["train_accuracy"] = float(accuracy_score(y, model.predict(X)))
            detail, pred = diagnostics(model, Xv, yv, modality, result["train_accuracy"])
            result.update(validation_accuracy=detail["accuracy"], diagnostics=detail)
            save_predictions(out / "validation_predictions.npy", pred)
    result.update(candidate=spec, seconds=time.monotonic() - start)
    write_json(out / "result.json", result)
