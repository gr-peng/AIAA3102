"""Reusable algorithm tools, selected by modality and experiment feedback."""
import re

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC


class CleanTable(BaseEstimator, TransformerMixin):
    def __init__(self, categorical=False):
        self.categorical = categorical

    def fit(self, X, y=None):
        frame = pd.DataFrame(X)
        self.numeric_ = [j for j in frame if pd.to_numeric(frame[j], errors="coerce").notna().sum()
                         == frame[j].notna().sum() and frame[j].notna().any()]
        return self

    def transform(self, X):
        frame = pd.DataFrame(X).copy()
        for j in frame:
            if not self.categorical and j in self.numeric_:
                frame[j] = pd.to_numeric(frame[j], errors="coerce").astype(float)
            else:
                frame[j] = frame[j].map(lambda v: "__MISSING__" if pd.isna(v) else str(v))
        return frame


class JoinText(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [" [FIELD] ".join("" if pd.isna(v) else str(v) for v in row) for row in X]


def vectorizer(kind):
    if kind == "word":
        return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000, sublinear_tf=True)
    if kind == "char":
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                              max_features=70000, sublinear_tf=True)
    return FeatureUnion([("word", vectorizer("word")), ("char", vectorizer("char"))])


def style(text):
    s = str(text)
    words = re.findall(r"\b\w+\b", s)
    return [len(s), len(words), sum(c.isupper() for c in s) / max(len(s), 1),
            s.count("?"), s.count("!"), sum(c.isdigit() for c in s),
            np.mean([len(w) for w in words]) if words else 0]


class PairDifference(BaseEstimator, TransformerMixin):
    """Shared vocabulary and A-B differences: no dependence on a dataset identity."""
    def __init__(self, kind="word"):
        self.kind = kind

    def fit(self, X, y=None):
        texts = np.asarray(X).astype(str)
        self.vectorizer_ = vectorizer(self.kind).fit(texts.ravel())
        features = np.asarray([style(a) + style(b) for a, b in texts])
        diff = features[:, :7] - features[:, 7:]
        self.scale_ = np.maximum(np.std(diff, axis=0), 1e-6)
        return self

    def transform(self, X):
        texts = np.asarray(X).astype(str)
        diff = self.vectorizer_.transform(texts[:, 0]) - self.vectorizer_.transform(texts[:, 1])
        meta = np.asarray([(np.asarray(style(a)) - style(b)) / self.scale_ for a, b in texts])
        return sparse.hstack([diff, sparse.csr_matrix(meta * 0.1)], format="csr")


class ImageFeatures(BaseEstimator, TransformerMixin):
    """Small, CPU-only generic image baseline; not a deep vision model."""
    def fit(self, X, y=None):
        self.shape_ = X.shape[1:]
        return self

    def transform(self, X):
        if X.shape[1:] != self.shape_:
            raise ValueError("Image shapes differ")
        X = np.asarray(X, dtype=float)
        if X.ndim == 3:
            X = X[..., None]
        if X.shape[1] in {1, 3, 4} and X.shape[-1] not in {1, 3, 4}:
            X = X.transpose(0, 2, 3, 1)
        rows = np.linspace(0, X.shape[1] - 1, min(16, X.shape[1])).astype(int)
        cols = np.linspace(0, X.shape[2] - 1, min(16, X.shape[2])).astype(int)
        small = X[:, rows][:, :, cols].reshape(len(X), -1)
        return np.concatenate([small, X.mean((1, 2)), X.std((1, 2))], axis=1)


def catalog(modality):
    candidates = [{"id": "majority", "family": "dummy"}]
    if modality == "tabular":
        candidates += [{"id": f"cat_d{d}", "family": "catboost", "depth": d,
                        "iterations": 600, "learning_rate": 0.05} for d in [4, 6, 8]]
        candidates += [{"id": "extra_trees", "family": "extra_trees"},
                       {"id": "linear", "family": "logistic", "C": 1.0}]
    elif modality in {"text", "text_pair"}:
        candidates += [{"id": f"{kind}_{family}_{c}", "family": family, "vectorizer": kind, "C": c}
                       for kind in ["word", "char", "both"] for family in ["logistic", "svm"]
                       for c in [0.1, 1.0, 10.0]]
    else:
        candidates += [{"id": f"image_linear_{c}", "family": "logistic", "C": c}
                       for c in [0.01, 0.1, 1.0]]
        candidates += [{"id": "image_trees", "family": "extra_trees"}]
    return candidates


def build(spec, modality, X, seed, threads):
    family = spec["family"]
    if family == "dummy":
        return Pipeline([("constant", ConstantFeatures()), ("model", DummyClassifier(strategy="most_frequent"))])
    if family == "catboost":
        from catboost import CatBoostClassifier
        return Pipeline([("clean", CleanTable(categorical=True)), ("model", CatBoostClassifier(
            iterations=spec["iterations"], depth=spec["depth"], learning_rate=spec["learning_rate"],
            cat_features=list(range(X.shape[1])), random_seed=seed, thread_count=threads,
            verbose=False, allow_writing_files=False, l2_leaf_reg=5))])
    if family == "extra_trees":
        estimator = ExtraTreesClassifier(n_estimators=400, min_samples_leaf=2,
                                         random_state=seed, n_jobs=threads)
    elif family == "svm":
        estimator = LinearSVC(C=spec["C"], max_iter=5000, random_state=seed,
                              fit_intercept=modality != "text_pair")
    else:
        estimator = LogisticRegression(C=spec["C"], max_iter=1500, solver="liblinear" if modality == "text_pair" else "lbfgs",
                                       fit_intercept=modality != "text_pair", random_state=seed)
    if modality == "text_pair":
        return Pipeline([("features", PairDifference(spec["vectorizer"])), ("model", estimator)])
    if modality == "text":
        return Pipeline([("join", JoinText()), ("features", vectorizer(spec["vectorizer"])), ("model", estimator)])
    if modality == "image":
        return Pipeline([("features", ImageFeatures()), ("scale", StandardScaler()), ("model", estimator)])
    cleaner = CleanTable().fit(X)
    numeric = cleaner.numeric_
    categorical = [j for j in range(X.shape[1]) if j not in numeric]
    transforms = []
    if numeric:
        transforms.append(("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                                              ("scale", StandardScaler())]), numeric))
    if categorical:
        transforms.append(("cat", OneHotEncoder(handle_unknown="ignore"), categorical))
    return Pipeline([("clean", cleaner), ("features", ColumnTransformer(transforms)), ("model", estimator)])


class ConstantFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.zeros((len(X), 1))
