"""Evaluate hybrid and rule risk bands against offline synthetic labels.

This is an evaluation-only script. Labels are never read by hybrid_engine.py
when calculating operational risk scores. SUSPICIOUS is treated as positive;
NORMAL and LEGITIMATE_EXCEPTION are treated as negative for binary metrics.
"""
from pathlib import Path
import argparse
import json
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)


def _binary_metrics(y_true, y_pred):
    """Return standard binary metrics and confusion-matrix counts."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix_labels": ["NOT_SUSPICIOUS", "SUSPICIOUS"],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "true_positive": int(((y_true == 1) & (y_pred == 1)).sum()),
        "false_positive": int(((y_true == 0) & (y_pred == 1)).sum()),
        "false_negative": int(((y_true == 1) & (y_pred == 0)).sum()),
        "true_negative": int(((y_true == 0) & (y_pred == 0)).sum()),
    }


def evaluate(evaluation_csv: str, output_dir: str):
    """Evaluate saved risk bands against synthetic labels for analysis only."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(evaluation_csv)
    required = {"evaluation_label", "hybrid_risk_category", "risk_category"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Evaluation file missing columns: {sorted(missing)}")

    df = df[df["evaluation_label"].notna()].copy()
    y_true = df["evaluation_label"].eq("SUSPICIOUS").astype(int)
    hybrid_pred = df["hybrid_risk_category"].isin(["MEDIUM", "HIGH"]).astype(int)
    rule_pred = df["risk_category"].isin(["MEDIUM", "HIGH"]).astype(int)

    results = {
        "evaluation_scope": "Only journeys present in the ML chronological test predictions",
        "rows_evaluated": int(len(df)),
        "positive_class": "SUSPICIOUS",
        "negative_classes": ["NORMAL", "LEGITIMATE_EXCEPTION"],
        "hybrid_medium_or_high_vs_suspicious": _binary_metrics(y_true, hybrid_pred),
        "rules_medium_or_high_vs_suspicious": _binary_metrics(y_true, rule_pred),
        "hybrid_risk_band_by_label": pd.crosstab(
            df["evaluation_label"], df["hybrid_risk_category"]
        ).to_dict(orient="index"),
        "limitations": [
            "scenario labels in this dataset are synthetic and are not verified incident ground truth.",
            "Only the chronological ML test subset is evaluated; do not generalise metrics to all journeys.",
            "MEDIUM/HIGH is treated as an alert for this diagnostic; operational alert policy may differ.",
            "Risk weights and thresholds are provisional and have not been calibrated on real incidents."
        ]
    }
    (out / "hybrid_metrics.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    pd.DataFrame([
        {"approach": "Rules only", **results["rules_medium_or_high_vs_suspicious"]},
        {"approach": "Hybrid", **results["hybrid_medium_or_high_vs_suspicious"]},
    ]).to_csv(out / "hybrid_vs_rules_metrics.csv", index=False)
    print(json.dumps(results, indent=2, default=str))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate hybrid output against synthetic labels.")
    parser.add_argument("--input", default="results/hybrid_test_evaluation_only.csv")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    evaluate(args.input, args.output_dir)
