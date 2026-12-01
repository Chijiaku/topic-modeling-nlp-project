"""End-to-end experiment runner: preprocessing -> models -> progressive sizes.

Run from the project root:
    .venv/bin/python experiments/run_experiments.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_corpus
from src.evaluation import (
    evaluate,
    plot_confusion_matrix,
    plot_learning_curves,
    progressive_evaluation,
)
from src.models import MODEL_NAMES, build_pipeline
from src.preprocessing import TextAnalyzer

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RANDOM_STATE = 42


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    report: dict = {"experiments": {}}

    # ------------------------------ Data ----------------------------------
    print("[1/4] Loading annotated corpus ...")
    corpus = load_corpus()
    X_train, y_train = corpus["X_train"], corpus["y_train"]
    X_test, y_test = corpus["X_test"], corpus["y_test"]
    labels = corpus["target_names"]
    print(f"  source: {corpus['source']}")
    print(f"  train: {len(X_train)} docs | test: {len(X_test)} docs | classes: {len(labels)}")
    report["dataset"] = {
        "source": corpus["source"],
        "n_train": len(X_train),
        "n_test": len(X_test),
        "n_classes": len(labels),
        "classes": labels,
        "removed_metadata": ["headers", "footers", "quotes"],
    }
    (RESULTS / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")

    # ------------- Step 1: preprocessing variants (small corpus) ------------
    print("[2/4] Comparing preprocessing strategies on 20% of the training corpus ...")
    X_small, _, y_small, _ = train_test_split(
        X_train, y_train, train_size=0.20, stratify=y_train, random_state=RANDOM_STATE
    )
    analyzers = {
        "raw_tfidf (no preprocessing)": None,
        "stopwords_removed": TextAnalyzer(strategy="none"),
        "stopwords+stemming": TextAnalyzer(strategy="stem"),
        "stopwords+lemmatization": TextAnalyzer(strategy="lemma"),
    }
    prep_results = {}
    for name, analyzer in analyzers.items():
        pipe = build_pipeline("naive_bayes", analyzer)
        t0 = time.perf_counter()
        pipe.fit(X_small, y_small)
        metrics = evaluate(pipe, X_test, y_test, labels)
        metrics["fit_seconds"] = round(time.perf_counter() - t0, 2)
        metrics.pop("_y_true")
        metrics.pop("_y_pred")
        prep_results[name] = metrics
        print(f"  {name:<30} acc {metrics['accuracy']:.4f} | f1 {metrics['f1_weighted']:.4f}")
    report["experiments"]["preprocessing_on_20pct"] = prep_results

    # ------------- Step 2: full-data model comparison ----------------------
    print("[3/4] Training all classifiers on the full training corpus ...")
    best_pipe, best_name, best_f1 = None, None, -1.0
    model_results = {}
    for name in MODEL_NAMES:
        pipe = build_pipeline(name, TextAnalyzer(strategy="stem"))
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - t0
        metrics = evaluate(pipe, X_test, y_test, labels)
        metrics["fit_seconds"] = round(fit_seconds, 2)
        print(f"  {name:<12} acc {metrics['accuracy']:.4f} | f1 {metrics['f1_weighted']:.4f} | {fit_seconds:.1f}s")
        if metrics["f1_weighted"] > best_f1:
            best_f1, best_name, best_pipe = metrics["f1_weighted"], name, pipe
            report["best_model"] = {"name": name, "criterion": "f1_weighted", "value": best_f1}
            best_y_true, best_y_pred = metrics["_y_true"], metrics["_y_pred"]
        metrics.pop("_y_true")
        metrics.pop("_y_pred")
        model_results[name] = metrics
    report["experiments"]["full_data_models"] = model_results
    print(f"  -> best model: {best_name} (weighted F1 {best_f1:.4f})")

    joblib.dump(best_pipe, RESULTS / "best_model.joblib")
    plot_confusion_matrix(best_y_true, best_y_pred, labels, RESULTS / "confusion_matrix.png")

    # ------------- Step 3: progressive / learning-curve test ----------------
    print("[4/4] Progressive evaluation: 5% -> 10% -> 25% -> 50% -> 100% of training data ...")
    progressive = []
    for name in MODEL_NAMES:
        print(f"  model: {name}")
        progressive.extend(
            progressive_evaluation(
                X_train, y_train, X_test, y_test, name, TextAnalyzer(strategy="stem")
            )
        )
    report["experiments"]["progressive_learning_curves"] = progressive
    plot_learning_curves(progressive, RESULTS / "learning_curves.png")

    # ------------------------------ Save -----------------------------------
    out = RESULTS / "metrics.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nDone. Metrics -> {out.relative_to(ROOT)}")
    print(f"Plots -> {RESULTS.relative_to(ROOT)}/confusion_matrix.png, learning_curves.png")
    print(f"Model -> {RESULTS.relative_to(ROOT)}/best_model.joblib")


if __name__ == "__main__":
    main()
