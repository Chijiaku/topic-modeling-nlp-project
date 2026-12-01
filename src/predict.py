"""Classify unseen documents with the trained pipeline.

Usage:
    python -m src.predict "your text here"
    python -m src.predict --file article.txt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np

from .evaluation import softmax

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "results" / "best_model.joblib"
LABELS_PATH = ROOT / "results" / "labels.json"


def classify(texts: List[str], model_path: Path = MODEL_PATH) -> List[Dict[str, object]]:
    """Return predicted topic and a confidence score for every input document."""
    pipeline = joblib.load(model_path)
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    predictions = pipeline.predict(texts)

    if hasattr(pipeline, "predict_proba"):
        scores = pipeline.predict_proba(texts)
    else:  # LinearSVC: softmax over decision scores, for display only
        scores = softmax(pipeline.decision_function(texts))

    return [
        {
            "topic": labels[int(label)],
            "confidence": round(float(np.max(scores[i])), 4),
            "preview": text[:120].replace("\n", " "),
        }
        for i, (text, label) in enumerate(zip(texts, predictions))
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Assign a topic to raw text.")
    parser.add_argument("text", nargs="?", help="Text to classify (quote it).")
    parser.add_argument("--file", type=Path, help="Path to a UTF-8 text file to classify.")
    args = parser.parse_args()

    if not args.text and not args.file:
        parser.error("Provide text as an argument or use --file PATH")
    texts = [args.file.read_text(encoding="utf-8")] if args.file else [args.text]

    for result in classify(texts):
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
