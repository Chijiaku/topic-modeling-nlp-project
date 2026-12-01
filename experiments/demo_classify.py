"""Classify unseen documents from three text genres with the saved model.

Run from the project root:
    .venv/bin/python experiments/demo_classify.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import DOMAIN_SAMPLES
from src.predict import classify

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main() -> None:
    texts = [sample["text"] for sample in DOMAIN_SAMPLES]
    predictions = classify(texts)
    rows = []
    for sample, prediction in zip(DOMAIN_SAMPLES, predictions):
        row = {
            "domain": sample["domain"],
            "sample": sample["name"],
            "expected_topic_hint": sample["expected_topic_hint"],
            "predicted_topic": prediction["topic"],
            "confidence": prediction["confidence"],
        }
        rows.append(row)
        print(
            f"[{row['domain']:<17}] {row['sample']:<18} "
            f"-> {row['predicted_topic']:<24} (hint: {row['expected_topic_hint']}, "
            f"confidence {row['confidence']:.2f})"
        )
    out = RESULTS / "domain_predictions.json"
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
