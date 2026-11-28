"""Shared runtime utilities for SuperAgent v2.0 controller and generated solutions."""
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    roc_auc_score,
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def resolve_image_path(
    base_dir: Path,
    raw_val: str,
    image_dir: str | None = None,
    extra_dirs: tuple[str, ...] = (),
) -> Path:
    """Resolve an image filename or relative/absolute path under base_dir and candidate image dirs."""
    base = Path(base_dir)
    raw_str = str(raw_val).strip()
    if not raw_str:
        raise FileNotFoundError("Empty image path value")
    p_raw = Path(raw_str)
    candidates: list[Path] = []
    if p_raw.is_absolute():
        candidates.append(p_raw)
    candidates.append(base / p_raw)
    seen_dirs: set[str] = set()
    search_dirs: list[str] = []
    for d in ([image_dir] if image_dir else []) + list(extra_dirs) + ["images"]:
        if d and d != "." and d not in seen_dirs:
            seen_dirs.add(d)
            search_dirs.append(d)
    for d in search_dirs:
        candidates.append(base / d / p_raw)
        if p_raw.name != raw_str:
            candidates.append(base / d / p_raw.name)
    for cand in candidates:
        if cand.is_file():
            return cand
    if not p_raw.suffix:
        for cand in candidates:
            for ext in sorted(IMAGE_EXTS):
                with_ext = Path(str(cand) + ext)
                if with_ext.is_file():
                    return with_ext
                with_upper = Path(str(cand) + ext.upper())
                if with_upper.is_file():
                    return with_upper
    raise FileNotFoundError(f"Could not resolve image path '{raw_str}' under {base}")


def cache_env_defaults() -> dict:
    """Resolve writable cache paths, preferring /data/ctz/yezzi/aiaa3102/cache."""
    default_root = Path("/data/ctz/yezzi/aiaa3102/cache")
    override = os.environ.get("SUPERAGENT_CACHE_DIR")
    if override:
        root = Path(override)
    elif default_root.parent.exists() and os.access(default_root.parent, os.W_OK):
        root = default_root
    else:
        root = Path(__file__).resolve().parents[1] / ".cache"
    tmp_dir = root.parent / "tmp"
    mapping = {
        "SUPERAGENT_CACHE_DIR": str(root),
        "HF_HOME": str(root / "huggingface"),
        "TORCH_HOME": str(root / "torch"),
        "TIMM_CACHE_DIR": str(root / "timm"),
        "MPLCONFIGDIR": str(root / "matplotlib"),
        "TMPDIR": str(tmp_dir),
    }
    for path_str in mapping.values():
        Path(path_str).mkdir(parents=True, exist_ok=True)
    return mapping


def gpu_inventory() -> list:
    """Return live GPU device inventory with free/total VRAM in GiB and optional utilization."""
    try:
        import subprocess
        import torch
        if not torch.cuda.is_available():
            return []
        util_map = {}
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=3, check=False,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    parts = [x.strip() for x in line.split(",")]
                    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                        util_map[int(parts[0])] = int(parts[1])
        except Exception:
            pass
        devices = []
        for idx in range(torch.cuda.device_count()):
            free_b, total_b = torch.cuda.mem_get_info(idx)
            item = {
                "index": idx,
                "name": torch.cuda.get_device_name(idx),
                "free_gb": round(free_b / (1024 ** 3), 2),
                "total_gb": round(total_b / (1024 ** 3), 2),
            }
            if idx in util_map:
                item["util_pct"] = util_map[idx]
            devices.append(item)
        return devices
    except Exception:
        return []


def pick_best_device(min_free_gb: float = 2.0) -> str:
    """Pick the CUDA device with lowest contention / maximum live free VRAM (>= min_free_gb), else cpu."""
    devices = gpu_inventory()
    eligible = [d for d in devices if d["free_gb"] >= min_free_gb]
    if not eligible:
        return "cpu"
    best = min(eligible, key=lambda d: (d.get("util_pct", 50), -d["free_gb"]))
    return f"cuda:{best['index']}"


def set_seed(seed: int) -> None:
    """Set deterministic seeds across stdlib, NumPy, and PyTorch if available."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def is_higher_better(metric: str) -> bool:
    """Return True if larger metric values indicate better performance."""
    return metric != "log_loss"


def encode_labels(y, classes=None):
    """Encode scalar labels into contiguous integer indices 0..C-1."""
    arr = np.asarray(y).reshape(-1)
    if classes is None:
        uniq = sorted(set(arr.tolist()), key=lambda v: str(v))
        classes_list = list(uniq)
    else:
        classes_list = list(classes)
    mapping = {c: i for i, c in enumerate(classes_list)}
    indices = np.asarray([mapping[v] for v in arr.tolist()], dtype=np.int64)
    return indices, classes_list


def decode_labels(indices, classes):
    """Map integer indices 0..C-1 back to original class labels."""
    idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    cls_arr = np.asarray(classes)
    return cls_arr[idx]


def compute_metric(y_true, y_pred=None, y_prob=None, metric: str = "accuracy") -> float:
    """Compute standardized classification metric from predictions and/or probabilities."""
    y_true_arr = np.asarray(y_true).reshape(-1)
    y_idx, classes = encode_labels(y_true_arr)
    if y_pred is None and y_prob is not None:
        prob_arr = np.asarray(y_prob)
        pred_idx = np.argmax(prob_arr, axis=1)
        y_pred_arr = decode_labels(pred_idx, classes)
    else:
        y_pred_arr = np.asarray(y_pred).reshape(-1)

    if metric == "accuracy":
        return float(accuracy_score(y_true_arr, y_pred_arr))
    if metric == "balanced_accuracy":
        return float(balanced_accuracy_score(y_true_arr, y_pred_arr))
    if metric == "f1_macro":
        return float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    if metric == "f1_weighted":
        return float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0))
    if metric == "f1_binary":
        pos_label = classes[-1] if len(classes) == 2 else 1
        return float(f1_score(y_true_arr, y_pred_arr, pos_label=pos_label, zero_division=0))
    if metric == "roc_auc":
        if y_prob is None:
            raise ValueError("roc_auc requires predicted probabilities")
        prob_arr = np.asarray(y_prob, dtype=np.float64)
        if prob_arr.ndim == 2 and prob_arr.shape[1] == 2:
            return float(roc_auc_score(y_idx, prob_arr[:, 1]))
        return float(roc_auc_score(y_idx, prob_arr, multi_class="ovr", average="macro"))
    if metric == "log_loss":
        if y_prob is None:
            raise ValueError("log_loss requires predicted probabilities")
        prob_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
        prob_arr = prob_arr / prob_arr.sum(axis=1, keepdims=True)
        return float(log_loss(y_idx, prob_arr, labels=list(range(len(classes)))))
    raise ValueError(f"Unsupported metric: {metric}")


def save_prediction_bundle(out_dir, preds, probs=None, classes=None) -> dict:
    """Write standardized preds.csv, preds.npy (no pickle), and optional probs.npy."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pred_arr = np.asarray(preds).reshape(-1)
    if pred_arr.dtype.kind == "O":
        pred_arr = np.asarray(pred_arr.tolist())
    if pred_arr.dtype.kind == "O":
        raise ValueError("Predicted labels must be scalar strings or numbers")
    csv_path = out / "preds.csv"
    npy_path = out / "preds.npy"
    pd.DataFrame({"row_index": np.arange(len(pred_arr)), "prediction": pred_arr}).to_csv(csv_path, index=False)
    np.save(npy_path, pred_arr, allow_pickle=False)
    paths = {"csv": str(csv_path), "npy": str(npy_path)}
    if probs is not None:
        prob_arr = np.asarray(probs, dtype=np.float32)
        probs_path = out / "probs.npy"
        np.save(probs_path, prob_arr, allow_pickle=False)
        paths["probs"] = str(probs_path)
    if classes is not None:
        import json
        (out / "classes.json").write_text(json.dumps(list(classes), ensure_ascii=False))
    return paths


def _read_table(path: Path) -> pd.DataFrame:
    ext = path.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(path)
    if ext == ".tsv":
        return pd.read_csv(path, sep="\t")
    if ext == ".parquet":
        return pd.read_parquet(path)
    if ext == ".jsonl":
        return pd.read_json(path, lines=True)
    raise ValueError(f"Unsupported table format: {path}")


def _npy_to_frame(arr: np.ndarray, spec: dict) -> np.ndarray | pd.DataFrame:
    if arr.ndim != 2:
        return arr
    fnames = spec.get("feature_names")
    if isinstance(fnames, list) and len(fnames) == arr.shape[1]:
        cols = [str(c) for c in fnames]
    else:
        cols = [f"f{i}" for i in range(arr.shape[1])]
    return pd.DataFrame(arr, columns=cols)


def load_dev_dataset(dev_dir):
    """Canonical dev loader aligned with splits.json, canonical_targets.npy, and canonical_folds.npy."""
    import json
    dev = Path(dev_dir)
    splits = json.loads((dev / "splits.json").read_text())
    spec = splits["task_spec"]
    fmt = spec["format"]
    y = np.load(dev / splits["targets_file"], allow_pickle=False)
    folds = np.load(dev / splits["folds_file"], allow_pickle=False)

    if fmt in {"csv", "tsv", "parquet", "jsonl"}:
        feats = spec["features"]
        dfs = [_read_table(dev / spec["train_path"])[feats]]
        vp = spec.get("val_path")
        if vp and (dev / vp).exists():
            dfs.append(_read_table(dev / vp)[feats])
        X = pd.concat(dfs, ignore_index=True)
        img_col = spec.get("image_col")
        if img_col and img_col in X.columns:
            img_dir = spec.get("image_dir")
            X = X.copy()
            X[img_col] = [
                str(resolve_image_path(dev, str(v), image_dir=img_dir, extra_dirs=("train_images", "val_images", "train", "val")).resolve())
                for v in X[img_col].tolist()
            ]
    elif fmt == "npy":
        allow_pickle = bool(spec.get("allow_pickle", True))
        X_tr = np.load(dev / spec["train_features_path"], allow_pickle=allow_pickle)
        vx = spec.get("val_features_path")
        if vx and (dev / vx).exists():
            X_val = np.load(dev / vx, allow_pickle=allow_pickle)
            X_arr = np.concatenate([X_tr, X_val], axis=0)
        else:
            X_arr = X_tr
        X = _npy_to_frame(X_arr, spec)
    elif fmt == "image_folder":
        X = [dev / r["rel_path"] for r in splits["image_records"]]
    else:
        raise ValueError(f"Unsupported format in load_dev_dataset: {fmt}")

    if len(X) != len(y) or len(y) != len(folds):
        raise ValueError(f"Row alignment mismatch: X={len(X)}, y={len(y)}, folds={len(folds)}")
    return X, y, folds, splits


def load_predict_inputs(data_dir, task_spec: dict):
    """Canonical prediction input loader returning exact same structure as load_dev_dataset."""
    import json
    ddir = Path(data_dir)
    fmt = task_spec["format"]
    if fmt in {"csv", "tsv", "parquet", "jsonl"}:
        ext = "." + fmt
        cands = sorted(ddir.glob(f"*{ext}"))
        target_file = next((p for p in cands if "test" in p.stem.lower()), cands[0] if cands else None)
        if not target_file:
            raise FileNotFoundError(f"No {ext} file found in {ddir}")
        df = _read_table(target_file)[task_spec["features"]].copy()
        img_col = task_spec.get("image_col")
        if img_col and img_col in df.columns:
            img_dir = task_spec.get("image_dir")
            df[img_col] = [
                str(resolve_image_path(ddir, str(v), image_dir=img_dir, extra_dirs=("images", "test_images", "test")).resolve())
                for v in df[img_col].tolist()
            ]
        return df
    if fmt == "npy":
        cands = [p for p in sorted(ddir.glob("*.npy")) if not p.name.lower().startswith("y_")]
        target_file = next((p for p in cands if "test" in p.stem.lower()), cands[0] if cands else None)
        if not target_file:
            raise FileNotFoundError(f"No feature .npy file found in {ddir}")
        arr = np.load(target_file, allow_pickle=bool(task_spec.get("allow_pickle", True)))
        return _npy_to_frame(arr, task_spec)
    if fmt == "image_folder":
        recs = sorted(json.loads((ddir / "test_files.json").read_text()), key=lambda r: r["row_index"])
        return [ddir / r["rel_path"] for r in recs]
    raise ValueError(f"Unsupported format in load_predict_inputs: {fmt}")
