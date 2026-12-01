"""Metrics, plots and progressive (learning-curve) evaluation utilities."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split  # noqa: E402

from .models import build_pipeline  # noqa: E402

RANDOM_STATE = 42


def evaluate(pipeline, X_test: Sequence[str], y_test: Sequence[int], target_names: List[str]) -> Dict[str, Any]:
    """Fit-free evaluation of a fitted pipeline on held-out data."""
    y_pred = pipeline.predict(X_test)
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_weighted": round(float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "recall_weighted": round(float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "classification_report": classification_report(
            y_test, y_pred, target_names=target_names, output_dict=True, zero_division=0
        ),
        "_y_true": list(y_test),
        "_y_pred": list(y_pred),
    }


def progressive_evaluation(
    X_train: Sequence[str],
    y_train: Sequence[int],
    X_test: Sequence[str],
    y_test: Sequence[int],
    model_name: str,
    analyzer,
    fractions: Sequence[float] = (0.05, 0.10, 0.25, 0.50, 1.00),
    **vectorizer_kwargs,
) -> List[Dict[str, Any]]:
    """Train on increasingly large stratified subsets of the corpus and score each."""
    rows: List[Dict[str, Any]] = []
    for fraction in fractions:
        if fraction >= 1.0:
            X_sub, y_sub = X_train, y_train
        else:
            X_sub, _, y_sub, _ = train_test_split(
                X_train,
                y_train,
                train_size=fraction,
                stratify=y_train,
                random_state=RANDOM_STATE,
            )
        pipe = build_pipeline(model_name, analyzer, **vectorizer_kwargs)
        t0 = time.perf_counter()
        pipe.fit(X_sub, y_sub)
        fit_seconds = time.perf_counter() - t0
        y_pred = pipe.predict(X_test)
        rows.append(
            {
                "model": model_name,
                "fraction": fraction,
                "n_train_docs": len(X_sub),
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "f1_weighted": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
                "fit_seconds": round(fit_seconds, 2),
            }
        )
        print(f"    {fraction:>5.0%} of train set | {len(X_sub):>5} docs | "
              f"acc {rows[-1]['accuracy']:.4f} | f1 {rows[-1]['f1_weighted']:.4f} | {fit_seconds:.1f}s")
    return rows


def plot_learning_curves(results: List[Dict[str, Any]], path: Path) -> None:
    """Plot test accuracy and weighted F1 against training-set size."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for metric, ax, title in [
        ("accuracy", axes[0], "Test accuracy vs training size"),
        ("f1_weighted", axes[1], "Weighted F1 vs training size"),
    ]:
        for model_name in sorted({r["model"] for r in results}):
            rows = sorted((r for r in results if r["model"] == model_name), key=lambda r: r["fraction"])
            xs = [r["n_train_docs"] for r in rows]
            ys = [r[metric] for r in rows]
            ax.plot(xs, ys, marker="o", label=model_name)
        ax.set_xlabel("Number of training documents")
        ax.set_ylabel(metric)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(
    y_true: Sequence[int], y_pred: Sequence[int], target_names: List[str], path: Path
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(13, 11))
    image = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(target_names)),
        yticks=np.arange(len(target_names)),
        xticklabels=target_names,
        yticklabels=target_names,
        xlabel="Predicted topic",
        ylabel="True topic",
        title="Confusion matrix (held-out test set)",
    )
    plt.setp(ax.get_xticklabels(), rotation=55, ha="right", rotation_mode="anchor", fontsize=7)
    plt.setp(ax.get_yticklabels(), fontsize=7)
    threshold = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(
                    j, i, format(cm[i, j], "d"),
                    ha="center", va="center", fontsize=6,
                    color="white" if cm[i, j] > threshold else "black",
                )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def softmax(scores: np.ndarray) -> np.ndarray:
    """Convert decision-function scores to a pseudo-probability distribution."""
    shifted = scores - np.max(scores, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)
