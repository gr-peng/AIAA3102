"""Composable, training-only feature recipes and calibrated model ensembles."""
import json

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

from .models import ConstantFeatures, JoinText, style


class TableRecipe(BaseEstimator, TransformerMixin):
    def __init__(self, features):
        self.features = features

    def fit(self, X, y=None):
        frame = pd.DataFrame(X)
        self.numeric_ = [i for i in frame if frame[i].notna().any() and
                         pd.to_numeric(frame[i], errors="coerce").notna().sum() == frame[i].notna().sum()]
        if self.features["numeric_mode"] == "categorical":
            self.numeric_ = []
        base = self._base(X)
        self.frequencies_ = {c: base[c].value_counts(normalize=True).to_dict() for c in base
                             if not pd.api.types.is_numeric_dtype(base[c])}
        return self

    def _base(self, X):
        frame = pd.DataFrame(index=np.arange(len(X)))
        for i in range(X.shape[1]):
            values = pd.Series(X[:, i])
            if i in self.numeric_:
                frame[f"f{i}"] = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).astype(float)
            else:
                frame[f"f{i}"] = values.map(lambda v: "__MISSING__" if pd.isna(v) else str(v))
        for a, b in self.features["interactions"]:
            frame[f"cross_{a}_{b}"] = [json.dumps([str(x), str(z)]) for x, z in zip(X[:, a], X[:, b])]
        return frame

    def transform(self, X):
        frame = self._base(np.asarray(X))
        if self.features["frequency"]:
            for c, counts in self.frequencies_.items():
                frame[f"freq_{c}"] = frame[c].map(counts).fillna(0.0).astype(float)
        return frame


def text_vectorizer(f):
    word = TfidfVectorizer(ngram_range=(1, f["word_ngram"]), min_df=f["min_df"],
                          max_features=f["max_features"], sublinear_tf=True, strip_accents="unicode")
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(f["char_min"], f["char_max"]),
                          min_df=f["min_df"], max_features=f["max_features"], sublinear_tf=True)
    if f["vectorizer"] == "word":
        return word
    if f["vectorizer"] == "char":
        return char
    return FeatureUnion([("word", word), ("char", char)], transformer_weights={"word": 1, "char": f["char_weight"]})


class PreferenceRecipe(BaseEstimator, TransformerMixin):
    def __init__(self, features):
        self.features = features

    def fit(self, X, y=None):
        X = np.asarray(X).astype(str)
        self.vectorizer_ = text_vectorizer(self.features).fit(X.ravel())
        differences = np.asarray([np.asarray(style(a)) - style(b) for a, b in X])
        self.scale_ = np.maximum(differences.std(axis=0), 1e-6)
        return self

    def transform(self, X):
        X = np.asarray(X).astype(str)
        diff = self.vectorizer_.transform(X[:, 0]) - self.vectorizer_.transform(X[:, 1])
        if self.features["style_weight"]:
            meta = np.asarray([(np.asarray(style(a)) - style(b)) / self.scale_ for a, b in X])
            diff = sparse.hstack([diff, sparse.csr_matrix(meta * self.features["style_weight"])])
        return diff.tocsr()


class PreferenceNB(BaseEstimator, TransformerMixin):
    """Supervised log-count ratios fitted ONLY to training preference differences."""
    def fit(self, X, y):
        positive, negative = X.maximum(0), (-X).maximum(0)
        y = np.asarray(y)
        p = np.asarray(positive[y == 1].sum(0) + negative[y == 0].sum(0)).ravel() + 1
        q = np.asarray(negative[y == 1].sum(0) + positive[y == 0].sum(0)).ravel() + 1
        self.ratio_ = np.log((p / p.sum()) / (q / q.sum()))
        return self

    def transform(self, X):
        return X.multiply(self.ratio_).tocsr()


class VisionRecipe(BaseEstimator, TransformerMixin):
    def __init__(self, features):
        self.features = features

    def fit(self, X, y=None):
        self.shape_ = X.shape[1:]
        self.scale_ = max(float(np.max(np.abs(X))), 1.0)
        return self

    def transform(self, X):
        if X.shape[1:] != self.shape_:
            raise ValueError("Inconsistent image geometry")
        X = np.asarray(X, dtype=np.float32) / self.scale_
        if X.ndim == 3:
            X = X[..., None]
        elif X.shape[1] in {1, 3, 4} and X.shape[-1] not in {1, 3, 4}:
            X = X.transpose(0, 2, 3, 1)
        size = self.features["size"]
        rows = np.linspace(0, X.shape[1] - 1, min(size, X.shape[1])).astype(int)
        cols = np.linspace(0, X.shape[2] - 1, min(size, X.shape[2])).astype(int)
        small = X[:, rows][:, :, cols]
        parts = [small.reshape(len(X), -1), X.mean((1, 2)), X.std((1, 2))]
        if self.features["histograms"]:
            parts.append(np.asarray([[np.histogram(im[..., c], bins=16, range=(-1, 1))[0] / (im.shape[0] * im.shape[1])
                                      for c in range(X.shape[-1])] for im in X]).reshape(len(X), -1))
        if self.features["hog"] and min(small.shape[1:3]) >= 2:
            gray = small.mean(-1)
            gy, gx = np.gradient(gray, axis=(1, 2))
            magnitude = np.hypot(gx, gy)
            bins = ((np.arctan2(gy, gx) % np.pi) / np.pi * 8).astype(int) % 8
            cells = []
            for rr in np.array_split(np.arange(gray.shape[1]), 4):
                for cc in np.array_split(np.arange(gray.shape[2]), 4):
                    hist = np.stack([(magnitude[:, rr][:, :, cc] * (bins[:, rr][:, :, cc] == b)).sum((1, 2)) for b in range(8)], axis=1)
                    cells.append(hist / np.maximum(np.linalg.norm(hist, axis=1, keepdims=True), 1e-6))
            parts.append(np.concatenate(cells, axis=1))
        return np.concatenate(parts, axis=1)


class ResearchEnsemble(ClassifierMixin, BaseEstimator):
    def __init__(self, spec, modality, seed=3102, threads=4):
        self.spec, self.modality, self.seed, self.threads = spec, modality, seed, threads

    def fit(self, X, y):
        self.classes_, counts = np.unique(y, return_counts=True)
        self.estimators_ = []
        for spec in self.spec["members"]:
            model = build_advanced(spec, self.modality, X, self.seed, self.threads)
            if self.spec["voting"] == "soft" and not hasattr(model, "predict_proba"):
                folds = min(3, int(counts.min()))
                if folds < 2:
                    raise ValueError("Soft SVM voting requires at least two training examples per class")
                model = CalibratedClassifierCV(model, cv=folds, method="sigmoid", n_jobs=1)
            self.estimators_.append(model.fit(X, y))
        return self

    def predict_proba(self, X):
        result = np.zeros((len(X), len(self.classes_)))
        for model, weight in zip(self.estimators_, self.spec["weights"]):
            if self.spec["voting"] == "soft":
                probs = model.predict_proba(X)
                indices = [np.where(self.classes_ == c)[0][0] for c in model.classes_]
                result[:, indices] += weight * probs
            else:
                result += weight * (np.asarray(model.predict(X)).reshape(-1, 1) == self.classes_[None, :])
        return result / sum(self.spec["weights"])

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def build_advanced(spec, modality, X, seed, threads):
    from sklearn.dummy import DummyClassifier
    family, params, f = spec["family"], spec.get("params", {}), spec.get("features", {})
    if family == "dummy":
        return Pipeline([("constant", ConstantFeatures()), ("model", DummyClassifier(strategy="most_frequent"))])
    if family == "ensemble":
        return ResearchEnsemble(spec, modality, seed, threads)
    params = dict(params)
    weight = params.pop("class_weight", "none")
    weight = None if weight == "none" else weight
    if family == "catboost":
        from catboost import CatBoostClassifier
        recipe = TableRecipe(f).fit(X)
        frame = recipe.transform(X[:1])
        cats = [c for c in frame if not pd.api.types.is_numeric_dtype(frame[c])]
        return Pipeline([("features", recipe), ("model", CatBoostClassifier(**params,
            cat_features=cats, random_seed=seed, thread_count=threads, verbose=False,
            allow_writing_files=False, auto_class_weights="Balanced" if weight else None))])
    if family in {"extra_trees", "random_forest"}:
        klass = ExtraTreesClassifier if family == "extra_trees" else RandomForestClassifier
        model = klass(**params, class_weight=weight, random_state=seed, n_jobs=threads)
    elif family == "svm":
        model = LinearSVC(**params, class_weight=weight, max_iter=8000, random_state=seed,
                          fit_intercept=modality != "text_pair")
    else:
        model = LogisticRegression(**params, class_weight=weight, max_iter=2000, random_state=seed,
            fit_intercept=modality != "text_pair", solver="liblinear" if modality == "text_pair" else "lbfgs")
    if modality == "text_pair":
        steps = [("features", PreferenceRecipe(f))]
        if f["nb_weight"]:
            steps.append(("log_count_ratio", PreferenceNB()))
    elif modality == "text":
        steps = [("join", JoinText()), ("tfidf", text_vectorizer(f))]
    elif modality == "image":
        steps = [("vision", VisionRecipe(f)), ("scale", StandardScaler())]
    else:
        numeric = Pipeline([("fill", SimpleImputer(strategy="median", keep_empty_features=True)), ("scale", StandardScaler())])
        encoder = ColumnTransformer([("numeric", numeric, make_column_selector(dtype_include=np.number)),
                                     ("categorical", OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_exclude=np.number))])
        steps = [("recipe", TableRecipe(f)), ("encode", encoder)]
    return Pipeline([*steps, ("model", model)])
