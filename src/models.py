"""Supervised classifiers and scikit-learn pipelines (vectorizer + classifier)."""
from __future__ import annotations

from typing import Callable, List

from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .preprocessing import make_vectorizer

RANDOM_STATE = 42
MODEL_NAMES = ("naive_bayes", "svm", "logreg")


def build_estimator(name: str) -> BaseEstimator:
    if name == "naive_bayes":
        return MultinomialNB(alpha=0.1)
    if name == "svm":
        return LinearSVC(C=1.0, max_iter=5000, random_state=RANDOM_STATE)
    if name == "logreg":
        return LogisticRegression(C=5.0, max_iter=2000, random_state=RANDOM_STATE)
    raise ValueError(f"Unknown model: {name}. Choose from {MODEL_NAMES}")


def build_pipeline(
    name: str,
    analyzer: Callable[[str], List[str]] | None = None,
    **vectorizer_kwargs,
) -> Pipeline:
    """Assemble a TF-IDF -> classifier pipeline (fitting happens on train only)."""
    return Pipeline(
        [
            ("tfidf", make_vectorizer(analyzer=analyzer, **vectorizer_kwargs)),
            ("clf", build_estimator(name)),
        ]
    )
