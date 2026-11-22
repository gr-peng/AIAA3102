"""Profiles and error diagnostics derived only from train and development validation."""
import hashlib

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import mutual_info_score

from .data import profile


def row_keys(X):
    if X.ndim == 2:
        return pd.util.hash_pandas_object(pd.DataFrame(X).astype(str), index=False).to_numpy()
    return np.asarray([hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest() for x in X])


def fold_group_keys(X, modality):
    if modality == "text_pair":
        # One underlying comparison can be stored with either orientation.
        return row_keys(np.sort(np.asarray(X, dtype=str), axis=1))
    return row_keys(X)


def detailed_profile(X, y, Xv, yv, config):
    result = profile(X, y, config)
    train_keys, val_keys = row_keys(X), row_keys(Xv)
    result.update(validation_rows=len(yv), training_duplicate_fraction=float(1 - len(set(train_keys)) / len(X)),
                  validation_overlap_fraction=float(np.isin(val_keys, train_keys).mean()),
                  validation_class_counts={str(c): int(n) for c, n in zip(*np.unique(yv, return_counts=True))})
    if result["modality"] == "text_pair":
        groups = fold_group_keys(X, "text_pair")
        result["unordered_pair_duplicate_fraction"] = 1 - len(set(groups)) / len(groups)
        result["unordered_pair_validation_overlap"] = float(
            np.isin(fold_group_keys(Xv, "text_pair"), groups).mean())
    if not set(np.unique(yv)).issubset(set(np.unique(y))):
        raise ValueError("Validation contains unseen classes")
    if X.shape[1:] != Xv.shape[1:]:
        raise ValueError("Train/validation feature geometry mismatch")
    if result["modality"] == "tabular":
        columns = []
        for j in range(X.shape[1]):
            values = pd.Series(X[:, j]); numeric = pd.to_numeric(values, errors="coerce")
            entry = {"index": j, "missing_fraction": float(values.isna().mean()),
                     "unique_values": int(values.nunique()),
                     "numeric_fraction": float(numeric.notna().mean())}
            finite = numeric[np.isfinite(numeric)]
            if len(finite):
                entry["numeric_quantiles"] = [float(v) for v in finite.quantile([0, .25, .5, .75, 1])]
            string_values = values.map(lambda v: "__MISSING__" if pd.isna(v) else str(v))
            entry["largest_category_fraction"] = float(string_values.value_counts(normalize=True).max())
            if entry["numeric_fraction"] > .95 and len(finite) > 10:
                bins = pd.qcut(numeric, q=10, duplicates="drop")
                categories = bins.map(str).astype(object).where(bins.notna(), "__MISSING__")
            else:
                categories = string_values
            entry["training_mutual_information"] = float(mutual_info_score(y, categories))
            columns.append(entry)
        result["columns"] = columns
    elif result["modality"] in {"text", "text_pair"}:
        result["text_columns"] = [{"index": j, "length_quantiles": np.quantile([len(str(v)) for v in X[:, j]], [0, .25, .5, .75, 1]).tolist(),
                                   "unique_fraction": len(set(map(str, X[:, j]))) / len(X)} for j in range(X.shape[1])]
    result["warnings"] = []
    if result["validation_overlap_fraction"]:
        result["warnings"].append("Exact feature rows overlap train/validation; apparent generalization may be optimistic. Splits remain as assigned.")
    return result


def wilson(correct, total):
    z = 1.96
    p = correct / total
    center = (p + z*z/(2*total)) / (1 + z*z/total)
    radius = z * np.sqrt(p*(1-p)/total + z*z/(4*total*total)) / (1 + z*z/total)
    return [float(center-radius), float(center+radius)]


def diagnostics(model, X, y, modality, train_accuracy=None):
    pred = np.asarray(model.predict(X)).reshape(-1)
    correct = pred == y
    accuracy = float(correct.mean())
    result = {"accuracy": accuracy, "accuracy_interval_95": wilson(int(correct.sum()), len(y)),
              "confusion_matrix": confusion_matrix(y, pred).tolist(),
              "class_report": classification_report(y, pred, output_dict=True, zero_division=0),
              "error_count": int((~correct).sum()), "slices": []}
    if train_accuracy is not None:
        result["train_validation_gap"] = train_accuracy - accuracy
    if modality == "tabular":
        candidates = [(f"column_{j}", np.asarray(["<missing>" if pd.isna(v) else str(v) for v in X[:, j]])) for j in range(X.shape[1])]
    elif modality in {"text", "text_pair"}:
        lengths = np.asarray([[len(str(v)) for v in row] for row in X])
        candidates = [("total_text_length", lengths.sum(1))]
        if modality == "text_pair":
            candidates.append(("length_difference", lengths[:, 0] - lengths[:, 1]))
    else:
        candidates = [("image_brightness", np.asarray(X).reshape(len(X), -1).mean(1))]
    for name, values in candidates:
        if values.dtype.kind in "fiu":
            cuts = np.unique(np.quantile(values, [.25, .5, .75]))
            groups = np.searchsorted(cuts, values).astype(str)
        else:
            groups = values
        levels, counts = np.unique(groups, return_counts=True)
        for level, count in zip(levels, counts):
            if count >= max(15, len(y) * .03):
                mask = groups == level
                # Anonymized groups prevent accidental task names/raw text entering prompts.
                label = hashlib.sha256(str(level).encode()).hexdigest()[:8]
                result["slices"].append({"feature": name, "group": label, "rows": int(count), "accuracy": float(correct[mask].mean())})
    result["slices"] = sorted(result["slices"], key=lambda s: s["accuracy"])[:10]
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(X)
        confidence = prob.max(1)
        result["confidence_bins"] = []
        for low, high in [(0, .6), (.6, .8), (.8, 1.00001)]:
            mask = (confidence >= low) & (confidence < high)
            if mask.any():
                result["confidence_bins"].append({"range": [low, min(high, 1)], "rows": int(mask.sum()),
                                                   "accuracy": float(correct[mask].mean()), "mean_confidence": float(confidence[mask].mean())})
    return result, pred


def paired_comparison(reference, candidate, y):
    a, b = reference == y, candidate == y
    return {"accuracy_gain": float(b.mean() - a.mean()), "fixed_errors": int((~a & b).sum()),
            "new_errors": int((a & ~b).sum()), "prediction_disagreement": float((reference != candidate).mean()),
            "note": "Descriptive comparison on reused validation; not an independent significance test."}
