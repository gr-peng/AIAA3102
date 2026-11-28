"""Zero-config task ingestion, strict test isolation, and canonical fold indexing."""
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .audit import digest, write_json
from .diagnostics import fold_group_keys
from .runtime_utils import encode_labels, gpu_inventory, resolve_image_path

TEST_TOKEN_RE = re.compile(r"(^|[_\-.])test($|[_\-.])", re.IGNORECASE)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
DOC_EXTS = {".md", ".txt", ".json", ".yaml", ".yml"}


def is_test_entry(name: str) -> bool:
    """Return True if a file or directory name represents a test split."""
    stem = Path(name).stem if "." in name and not Path(name).name.startswith(".") else name
    return bool(TEST_TOKEN_RE.search(name) or TEST_TOKEN_RE.search(stem))


def _copy_or_link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def resolve_task_source(task_dir=None, task_contract=None) -> tuple[Path, dict | None]:
    """Resolve task root directory and optional explicit contract JSON."""
    if task_contract:
        cpath = Path(task_contract).resolve()
        contract = json.loads(cpath.read_text())
        contract["_base"] = str(cpath.parent)
        split_files = []
        for sname, sinfo in contract.get("splits", {}).items():
            for v in sinfo.values():
                split_files.append((cpath.parent / v).resolve())
        common = Path(os.path.commonpath([str(p.parent) for p in split_files])) if split_files else cpath.parent
        return common, contract
    if not task_dir:
        raise ValueError("Provide either --task-dir or --task")
    tdir = Path(task_dir).resolve()
    if not tdir.is_dir():
        raise ValueError(f"Task directory does not exist: {tdir}")
    return tdir, None


def prepare_dev_workspace(task_dir: Path, run_dir: Path) -> tuple[Path, dict]:
    """Expose ONLY non-test files inside run_dir/dev_data and hash them (never test files)."""
    dev_dir = run_dir / "dev_data"
    dev_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for root, dirs, files in os.walk(task_dir):
        rel_root = Path(root).relative_to(task_dir)
        # Prune any hidden dirs or test directories before descending.
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not is_test_entry(d))
        for fname in sorted(files):
            if fname.startswith(".") or is_test_entry(fname):
                continue
            src = Path(root) / fname
            rel_path = rel_root / fname if rel_root != Path(".") else Path(fname)
            dst = dev_dir / rel_path
            _copy_or_link(src, dst)
            manifest[str(rel_path)] = digest(src)
    return dev_dir, manifest


def _sample_table(path: Path) -> dict:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path, nrows=200)
        with path.open("rb") as f:
            row_count = sum(1 for _ in f) - 1
    elif suffix == ".tsv":
        df = pd.read_csv(path, sep="\t", nrows=200)
        with path.open("rb") as f:
            row_count = sum(1 for _ in f) - 1
    elif suffix == ".parquet":
        full = pd.read_parquet(path)
        row_count = len(full)
        df = full.head(200)
    else:
        full = pd.read_json(path, lines=True)
        row_count = len(full)
        df = full.head(200)
    cols = []
    for c in df.columns:
        s = df[c]
        cols.append({
            "name": str(c),
            "dtype": str(s.dtype),
            "missing_in_sample": float(s.isna().mean()),
            "unique_in_sample": int(s.nunique(dropna=True)),
            "mean_str_len": round(float(s.dropna().astype(str).str.len().mean() if s.notna().any() else 0.0), 1),
        })
    samples = []
    for _, row in df.head(5).iterrows():
        samples.append({str(k): (None if pd.isna(v) else str(v)[:180]) for k, v in row.items()})
    return {"format": suffix.lstrip("."), "approx_rows": max(0, int(row_count)), "columns": cols, "sample_rows": samples}


def _sample_npy(path: Path) -> dict:
    try:
        arr = np.load(path, allow_pickle=False)
        used_pickle = False
    except ValueError:
        arr = np.load(path, allow_pickle=True)
        used_pickle = True
    info = {"shape": list(arr.shape), "dtype": str(arr.dtype), "allow_pickle": used_pickle}
    if arr.ndim == 1:
        vals, cnts = np.unique(arr, return_counts=True)
        info["unique_count"] = int(len(vals))
        info["top_values"] = {str(v): int(c) for v, c in list(zip(vals.tolist(), cnts.tolist()))[:12]}
    elif arr.ndim == 2:
        info["sample_rows"] = [[None if pd.isna(v) else str(v)[:80] for v in row] for row in arr[:3]]
    elif arr.ndim in (3, 4):
        info["min"] = float(np.nanmin(arr[:64]))
        info["max"] = float(np.nanmax(arr[:64]))
    return info


def inspect_dev_dir(dev_dir: Path, contract: dict | None = None) -> dict:
    """Create a generic, dataset-agnostic inspection summary for the LLM ingestion/EDA step."""
    files = []
    docs = {}
    tables = {}
    arrays = {}
    image_dirs = {}

    for p in sorted(dev_dir.rglob("*")):
        if p.is_dir():
            imgs = [x for x in p.iterdir() if x.is_file() and x.suffix.lower() in IMAGE_EXTS]
            if imgs:
                rel = str(p.relative_to(dev_dir))
                sample_sizes = []
                modes = set()
                try:
                    from PIL import Image
                    for im_path in imgs[:5]:
                        with Image.open(im_path) as im:
                            sample_sizes.append(list(im.size))
                            modes.add(im.mode)
                except Exception:
                    pass
                image_dirs[rel] = {"image_count": len(imgs), "sample_sizes": sample_sizes, "modes": sorted(modes)}
            continue
        rel = str(p.relative_to(dev_dir))
        if rel in {"splits.json", "canonical_targets.npy", "canonical_folds.npy"}:
            continue
        files.append({"path": rel, "bytes": p.stat().st_size})
        ext = p.suffix.lower()
        if ext in DOC_EXTS and p.stat().st_size <= 65536 and rel not in docs:
            docs[rel] = p.read_text(errors="replace")[:6000]
        elif ext in {".csv", ".tsv", ".parquet", ".jsonl"}:
            try:
                tables[rel] = _sample_table(p)
            except Exception as exc:
                tables[rel] = {"error": str(exc)}
        elif ext == ".npy":
            try:
                arrays[rel] = _sample_npy(p)
            except Exception as exc:
                arrays[rel] = {"error": str(exc)}

    mem_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024 ** 3), 1)
    return {
        "files": files,
        "docs": docs,
        "tables": tables,
        "arrays": arrays,
        "image_dirs": image_dirs,
        "explicit_contract": contract,
        "hardware": {
            "cpu_count": os.cpu_count(),
            "ram_gb": mem_gb,
            "gpus": gpu_inventory(),
        },
    }


def _find_split_table(dev_dir: Path, keyword: str) -> Path | None:
    for ext in (".csv", ".tsv", ".parquet", ".jsonl"):
        for p in sorted(dev_dir.glob(f"*{ext}")):
            if keyword in p.stem.lower():
                return p
    return None


def _read_table_file(path: Path) -> pd.DataFrame:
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


def _detect_image_table_column(
    dev_dir: Path,
    df: pd.DataFrame,
    features: list[str],
    image_dirs: dict | None = None,
) -> tuple[str | None, str | None]:
    """Detect a table column holding image paths/IDs when >=80% of sampled values resolve on disk."""
    from collections import Counter

    extra_dirs = tuple(
        dict.fromkeys(
            list((image_dirs or {}).keys()) + ["images", "train_images", "val_images", "train", "val"]
        )
    )
    str_cols = [c for c in features if c in df.columns and not pd.api.types.is_numeric_dtype(df[c])]
    if not str_cols:
        return None, None

    def _col_priority(col: str) -> tuple[int, int]:
        cl = str(col).lower()
        name_hit = int(any(tok in cl for tok in ("img", "image", "file", "path", "photo", "pic")))
        vals = [str(v).strip() for v in df[col].dropna().head(10).tolist()]
        ext_hit = int(any(Path(v).suffix.lower() in IMAGE_EXTS for v in vals))
        return (ext_hit, name_hit)

    for col in sorted(str_cols, key=_col_priority, reverse=True):
        samples = [str(v).strip() for v in df[col].dropna().head(20).tolist() if str(v).strip()]
        if not samples:
            continue
        resolved = []
        for val in samples:
            try:
                resolved.append(resolve_image_path(dev_dir, val, extra_dirs=extra_dirs))
            except FileNotFoundError:
                pass
        if len(resolved) >= max(1, int(0.8 * len(samples))):
            parents = []
            for p in resolved:
                try:
                    rel_parent = p.resolve().relative_to(dev_dir.resolve()).parent
                    if rel_parent != Path("."):
                        parents.append(str(rel_parent))
                except ValueError:
                    pass
            matched_dir = Counter(parents).most_common(1)[0][0] if parents else None
            return str(col), matched_dir
    return None, None


def infer_fallback_task_spec(dev_dir: Path, inspect_info: dict, contract: dict | None = None) -> dict:
    """Deterministic fallback TaskSpec inference if LLM output is unavailable/invalid."""
    if contract:
        fmt = contract["format"]
        splits = contract.get("splits", {})
        if fmt == "csv":
            tr_file = Path(splits["train"]["file"]).name
            val_file = Path(splits["val"]["file"]).name if "val" in splits else None
            return {
                "format": "csv",
                "modality": contract.get("modality", "auto"),
                "metric": contract.get("metric", "accuracy"),
                "features": contract.get("features", []),
                "target": contract["target"],
                "train_path": tr_file,
                "val_path": val_file,
            }
        if fmt == "npy":
            return {
                "format": "npy",
                "modality": contract.get("modality", "auto"),
                "metric": contract.get("metric", "accuracy"),
                "allow_pickle": bool(contract.get("allow_pickle", True)),
                "train_features_path": Path(splits["train"]["features"]).name,
                "train_labels_path": Path(splits["train"]["labels"]).name,
                "val_features_path": Path(splits["val"]["features"]).name if "val" in splits else None,
                "val_labels_path": Path(splits["val"]["labels"]).name if "val" in splits else None,
            }

    tr_tab = _find_split_table(dev_dir, "train")
    if tr_tab:
        val_tab = _find_split_table(dev_dir, "val") or _find_split_table(dev_dir, "valid")
        df = _read_table_file(tr_tab)
        target = next((c for c in df.columns if "label" in c.lower() or "target" in c.lower()), df.columns[-1])
        feats = [c for c in df.columns if c != target]
        img_col, img_dir = _detect_image_table_column(dev_dir, df, [str(c) for c in feats], inspect_info.get("image_dirs"))
        if img_col:
            return {
                "format": tr_tab.suffix.lstrip("."),
                "modality": "image",
                "metric": "accuracy",
                "features": [str(c) for c in feats],
                "target": str(target),
                "image_col": img_col,
                "image_dir": img_dir,
                "train_path": tr_tab.name,
                "val_path": val_tab.name if val_tab else None,
            }
        avg_lens = [float(df[c].dropna().astype(str).str.len().mean() or 0) for c in feats]
        if len(feats) == 2 and max(avg_lens) > 30:
            modality = "text_pair"
        elif max(avg_lens or [0]) > 45:
            modality = "text"
        else:
            modality = "tabular"
        return {
            "format": tr_tab.suffix.lstrip("."),
            "modality": modality,
            "metric": "accuracy",
            "features": [str(c) for c in feats],
            "target": str(target),
            "train_path": tr_tab.name,
            "val_path": val_tab.name if val_tab else None,
        }

    npy_files = sorted(p.name for p in dev_dir.glob("*.npy"))
    if npy_files:
        tr_x = next((n for n in npy_files if "train" in n.lower() and not n.lower().startswith("y")), None)
        tr_y = next((n for n in npy_files if "train" in n.lower() and n.lower().startswith("y")), None)
        val_x = next((n for n in npy_files if "val" in n.lower() and not n.lower().startswith("y")), None)
        val_y = next((n for n in npy_files if "val" in n.lower() and n.lower().startswith("y")), None)
        if tr_x and tr_y:
            arr = np.load(dev_dir / tr_x, allow_pickle=True)
            modality = "image" if arr.ndim in (3, 4) else "tabular"
            return {
                "format": "npy",
                "modality": modality,
                "metric": "accuracy",
                "allow_pickle": arr.dtype == object,
                "train_features_path": tr_x,
                "train_labels_path": tr_y,
                "val_features_path": val_x,
                "val_labels_path": val_y,
            }

    if inspect_info.get("image_dirs"):
        has_train = any(k.startswith("train/") for k in inspect_info["image_dirs"])
        has_val = any(k.startswith("val/") for k in inspect_info["image_dirs"])
        return {
            "format": "image_folder",
            "modality": "image",
            "metric": "accuracy",
            "train_dir": "train" if has_train else ".",
            "val_dir": "val" if has_val else None,
        }
    raise ValueError("Could not infer task format from dev_data")


def _load_dev_modality_data(dev_dir: Path, spec: dict):
    fmt = spec["format"]
    if fmt in {"csv", "tsv", "parquet", "jsonl"}:
        tr_df = _read_table_file(dev_dir / spec["train_path"])
        target = spec["target"]
        features = spec.get("features") or [c for c in tr_df.columns if c != target]
        spec["features"] = features
        X_tr = tr_df[features].to_numpy()
        y_tr = tr_df[target].to_numpy()
        val_path = spec.get("val_path")
        if val_path and (dev_dir / val_path).exists():
            val_df = _read_table_file(dev_dir / val_path)
            X_val = val_df[features].to_numpy()
            y_val = val_df[target].to_numpy()
            X = np.concatenate([X_tr, X_val], axis=0)
            y = np.concatenate([y_tr, y_val], axis=0)
            src_split = np.array(["train"] * len(y_tr) + ["val"] * len(y_val))
        else:
            X, y = X_tr, y_tr
            src_split = np.array(["train"] * len(y_tr))
        return X, y, src_split, None

    if fmt == "npy":
        allow_pickle = bool(spec.get("allow_pickle", True))
        def _load_y(path: Path):
            try:
                return np.load(path, allow_pickle=False)
            except ValueError:
                return np.load(path, allow_pickle=allow_pickle)

        X_tr = np.load(dev_dir / spec["train_features_path"], allow_pickle=allow_pickle)
        y_tr = _load_y(dev_dir / spec["train_labels_path"])
        vx, vy = spec.get("val_features_path"), spec.get("val_labels_path")
        if vx and vy and (dev_dir / vx).exists() and (dev_dir / vy).exists():
            X_val = np.load(dev_dir / vx, allow_pickle=allow_pickle)
            y_val = _load_y(dev_dir / vy)
            X = np.concatenate([X_tr, X_val], axis=0)
            y = np.concatenate([y_tr, y_val], axis=0)
            src_split = np.array(["train"] * len(y_tr) + ["val"] * len(y_val))
        else:
            X, y = X_tr, y_tr
            src_split = np.array(["train"] * len(y_tr))
        return X, y, src_split, None

    if fmt == "image_folder":
        records = []
        for split_key, split_name in [("train_dir", "train"), ("val_dir", "val")]:
            rel_dir = spec.get(split_key)
            if not rel_dir:
                continue
            base = dev_dir / rel_dir
            if not base.is_dir():
                continue
            for cls_dir in sorted(p for p in base.iterdir() if p.is_dir() and not p.name.startswith(".")):
                for img in sorted(p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS):
                    records.append({"rel_path": str(img.relative_to(dev_dir)), "label": cls_dir.name, "split": split_name})
        if not records:
            raise ValueError("No images found in image_folder splits")
        y = np.array([r["label"] for r in records])
        src_split = np.array([r["split"] for r in records])
        X = np.array([[r["rel_path"]] for r in records], dtype=object)
        return X, y, src_split, records

    raise ValueError(f"Unsupported TaskSpec format: {fmt}")


def build_canonical_splits(dev_dir: Path, task_spec: dict, run_dir: Path, n_folds: int = 5, seed: int = 3102) -> dict:
    """Create unified dev_data/splits.json, canonical folds/targets, and unlabeled val_smoke_data/."""
    if task_spec.get("format") in {"csv", "tsv", "parquet", "jsonl"} and not task_spec.get("image_col"):
        tr_df_probe = _read_table_file(dev_dir / task_spec["train_path"])
        probe_feats = task_spec.get("features") or [c for c in tr_df_probe.columns if c != task_spec.get("target")]
        img_col, img_dir = _detect_image_table_column(dev_dir, tr_df_probe, [str(c) for c in probe_feats])
        if img_col:
            task_spec["modality"] = "image"
            task_spec["image_col"] = img_col
            if img_dir and not task_spec.get("image_dir"):
                task_spec["image_dir"] = img_dir

    X, y, src_split, img_records = _load_dev_modality_data(dev_dir, task_spec)
    y_idx, classes = encode_labels(y)
    modality = task_spec.get("modality", "auto")
    if modality == "auto":
        if X.ndim in (3, 4) or task_spec["format"] == "image_folder":
            modality = "image"
        elif X.ndim == 2:
            lens = [np.mean([len(str(v)) for v in X[:500, j]]) for j in range(X.shape[1])]
            modality = "text" if max(lens) > 45 else "tabular"
        task_spec["modality"] = modality

    _, counts = np.unique(y_idx, return_counts=True)
    eff_folds = max(2, min(int(n_folds), int(counts.min())))
    groups = fold_group_keys(X, modality)
    if len(set(groups)) < len(groups) and len(set(groups)) >= eff_folds:
        splitter = StratifiedGroupKFold(n_splits=eff_folds, shuffle=True, random_state=seed)
        split_iter = splitter.split(X, y_idx, groups)
        cv_method = "stratified_group_kfold"
    else:
        splitter = StratifiedKFold(n_splits=eff_folds, shuffle=True, random_state=seed)
        split_iter = splitter.split(X, y_idx)
        cv_method = "stratified_kfold"

    folds = np.full(len(y), -1, dtype=np.int64)
    for fold_id, (_, val_idx) in enumerate(split_iter):
        folds[val_idx] = fold_id

    if y.dtype.kind == "O":
        y = np.asarray(y.tolist())
    np.save(dev_dir / "canonical_targets.npy", y, allow_pickle=False)
    np.save(dev_dir / "canonical_folds.npy", folds, allow_pickle=False)
    np.save(dev_dir / "canonical_source_splits.npy", src_split, allow_pickle=False)

    splits_meta = {
        "n_dev": int(len(y)),
        "n_train_orig": int((src_split == "train").sum()),
        "n_val_orig": int((src_split == "val").sum()),
        "n_folds": int(eff_folds),
        "cv_method": cv_method,
        "classes": [c.item() if hasattr(c, "item") else c for c in classes],
        "modality": modality,
        "metric": task_spec.get("metric", "accuracy"),
        "format": task_spec["format"],
        "task_spec": task_spec,
        "targets_file": "canonical_targets.npy",
        "folds_file": "canonical_folds.npy",
        "source_splits_file": "canonical_source_splits.npy",
    }
    if img_records is not None:
        splits_meta["image_records"] = img_records
    write_json(dev_dir / "splits.json", splits_meta)

    # Build tiny label-free val_smoke_data mirroring test format for smoke verification of --mode predict.
    smoke_dir = run_dir / "val_smoke_data"
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)
    smoke_dir.mkdir(parents=True, exist_ok=True)
    smoke_n = min(16, len(y))
    fmt = task_spec["format"]
    if fmt in {"csv", "tsv", "parquet", "jsonl"}:
        src_path = dev_dir / (task_spec.get("val_path") or task_spec["train_path"])
        df = _read_table_file(src_path).head(smoke_n)
        df_unlabeled = df[task_spec["features"]].copy()
        img_col = task_spec.get("image_col")
        if img_col and img_col in df_unlabeled.columns:
            smoke_img_dir = smoke_dir / "images"
            smoke_img_dir.mkdir(parents=True, exist_ok=True)
            rewritten = []
            for idx, raw_val in enumerate(df_unlabeled[img_col].tolist()):
                src_img = resolve_image_path(
                    dev_dir, str(raw_val), image_dir=task_spec.get("image_dir"),
                    extra_dirs=("train_images", "val_images", "train", "val"),
                )
                fname = f"{idx:04d}_{src_img.name}"
                _copy_or_link(src_img, smoke_img_dir / fname)
                rewritten.append(f"images/{fname}")
            df_unlabeled[img_col] = rewritten
        smoke_n = len(df_unlabeled)
        out_name = "test." + fmt
        if fmt == "csv":
            df_unlabeled.to_csv(smoke_dir / out_name, index=False)
        elif fmt == "tsv":
            df_unlabeled.to_csv(smoke_dir / out_name, sep="\t", index=False)
        elif fmt == "parquet":
            df_unlabeled.to_parquet(smoke_dir / out_name, index=False)
        else:
            df_unlabeled.to_json(smoke_dir / out_name, orient="records", lines=True)
    elif fmt == "npy":
        src_x = dev_dir / (task_spec.get("val_features_path") or task_spec["train_features_path"])
        arr = np.load(src_x, allow_pickle=bool(task_spec.get("allow_pickle", True)))[:smoke_n]
        smoke_n = len(arr)
        out_name = src_x.name.replace("val", "test").replace("train", "test")
        if "test" not in out_name.lower():
            out_name = "X_test.npy"
        np.save(smoke_dir / out_name, arr, allow_pickle=(arr.dtype == object))
    elif fmt == "image_folder":
        test_img_dir = smoke_dir / "test"
        test_img_dir.mkdir(parents=True, exist_ok=True)
        chosen = img_records[:smoke_n]
        manifest_rows = []
        for idx, rec in enumerate(chosen):
            src_img = dev_dir / rec["rel_path"]
            fname = f"{idx:04d}_{src_img.name}"
            _copy_or_link(src_img, test_img_dir / fname)
            manifest_rows.append({"row_index": idx, "rel_path": f"test/{fname}"})
        smoke_n = len(chosen)
        write_json(smoke_dir / "test_files.json", manifest_rows)

    splits_meta["smoke_expected_rows"] = int(smoke_n)
    write_json(dev_dir / "splits.json", splits_meta)
    return splits_meta


def prepare_test_staging(task_dir: Path, task_spec: dict, staging_dir: Path, contract: dict | None = None):
    """Stage ONLY test feature inputs (no labels!) for one-shot evaluate-v2. Returns (staging_dir, y_test_or_None)."""
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    fmt = task_spec["format"]
    if fmt in {"csv", "tsv", "parquet", "jsonl"}:
        if contract and "test" in contract.get("splits", {}):
            test_file = Path(contract["splits"]["test"]["file"])
            if not test_file.is_absolute():
                test_file = Path(contract["_base"]) / test_file
        else:
            test_file = _find_split_table(task_dir, "test")
        if not test_file or not test_file.exists():
            raise FileNotFoundError("Could not locate test table file in task_dir")
        df = _read_table_file(test_file)
        y_test = df[task_spec["target"]].to_numpy() if task_spec.get("target") in df.columns else None
        feats = task_spec["features"]
        df_x = df[feats].copy()
        hashes = [digest(test_file)]
        img_col = task_spec.get("image_col")
        if img_col and img_col in df_x.columns:
            staged_img_dir = staging_dir / "images"
            staged_img_dir.mkdir(parents=True, exist_ok=True)
            rewritten = []
            img_hashes = []
            test_img_dir = task_spec.get("test_image_dir") or task_spec.get("image_dir")
            for idx, raw_val in enumerate(df_x[img_col].tolist()):
                src_img = resolve_image_path(
                    task_dir, str(raw_val), image_dir=test_img_dir,
                    extra_dirs=("images", "test_images", "test"),
                )
                fname = f"{idx:06d}_{src_img.name}"
                _copy_or_link(src_img, staged_img_dir / fname)
                rewritten.append(f"images/{fname}")
                img_hashes.append(digest(src_img))
            df_x[img_col] = rewritten
            hashes.append(hashlib.sha256("".join(img_hashes).encode()).hexdigest())
        out_path = staging_dir / test_file.name
        if fmt == "csv":
            df_x.to_csv(out_path, index=False)
        elif fmt == "tsv":
            df_x.to_csv(out_path, sep="\t", index=False)
        elif fmt == "parquet":
            df_x.to_parquet(out_path, index=False)
        else:
            df_x.to_json(out_path, orient="records", lines=True)
        return staging_dir, y_test, hashes

    if fmt == "npy":
        if contract and "test" in contract.get("splits", {}):
            test_x = Path(contract["splits"]["test"]["features"])
            if not test_x.is_absolute():
                test_x = Path(contract["_base"]) / test_x
            test_y = contract["splits"]["test"].get("labels")
            if test_y:
                test_y = Path(test_y) if Path(test_y).is_absolute() else Path(contract["_base"]) / test_y
        else:
            npy_files = sorted(task_dir.glob("*.npy"))
            test_x = next((p for p in npy_files if "test" in p.name.lower() and not p.name.lower().startswith("y")), None)
            test_y = next((p for p in npy_files if "test" in p.name.lower() and p.name.lower().startswith("y")), None)
        if not test_x or not test_x.exists():
            raise FileNotFoundError("Could not locate test features .npy file")
        _copy_or_link(test_x, staging_dir / test_x.name)
        hashes = [digest(test_x)]
        y_test = None
        if test_y and Path(test_y).exists():
            try:
                y_test = np.load(test_y, allow_pickle=False)
            except ValueError:
                y_test = np.load(test_y, allow_pickle=bool(task_spec.get("allow_pickle", True)))
            hashes.append(digest(test_y))
        return staging_dir, y_test, hashes

    if fmt == "image_folder":
        test_root = task_dir / "test"
        if not test_root.is_dir():
            raise FileNotFoundError("Could not locate test/ image directory")
        # Check if labeled subfolders exist (test/<class>/*) or flat unlabeled (test/*)
        subdirs = sorted(p for p in test_root.iterdir() if p.is_dir() and not p.name.startswith("."))
        staged_test = staging_dir / "test"
        staged_test.mkdir(parents=True, exist_ok=True)
        manifest_rows = []
        hashes = []
        y_list = []
        idx = 0
        if subdirs:
            for cls_dir in subdirs:
                for img in sorted(p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS):
                    fname = f"{idx:06d}_{img.name}"
                    _copy_or_link(img, staged_test / fname)
                    manifest_rows.append({"row_index": idx, "rel_path": f"test/{fname}"})
                    y_list.append(cls_dir.name)
                    hashes.append(digest(img))
                    idx += 1
            y_test = np.array(y_list)
        else:
            for img in sorted(p for p in test_root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS):
                _copy_or_link(img, staged_test / img.name)
                manifest_rows.append({"row_index": idx, "rel_path": f"test/{img.name}"})
                hashes.append(digest(img))
                idx += 1
            y_test = None
        write_json(staging_dir / "test_files.json", manifest_rows)
        test_hash = hashlib.sha256("".join(hashes).encode()).hexdigest()
        return staging_dir, y_test, [test_hash]

    raise ValueError(f"Unsupported format for test staging: {fmt}")
