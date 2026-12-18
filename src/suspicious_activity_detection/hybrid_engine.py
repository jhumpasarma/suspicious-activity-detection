"""Hybrid rule + ML scoring prototype.

Inputs:
  1) results/rule_alerts_by_journey.csv
  2) results/ml_test_predictions.csv

Important:
- ML predictions currently exist only for the chronological test partition (150 journeys).
- Therefore this script creates hybrid scores only for those 150 journeys.
- The synthetic evaluation label is retained only in a separate evaluation file and is
  NEVER used to calculate the hybrid score.
- Weights and thresholds are provisional research settings, not production calibration.
"""
from pathlib import Path
import argparse
import json
import pandas as pd

# Transparent v1 score composition (maximum = 100):
# 60% of the existing rule score + 15 IF flag + 10 reconstruction flag
# + 15 when XGBoost predicts SUSPICIOUS.
RULE_WEIGHT = 0.60
IF_BONUS = 15
RECON_BONUS = 10
XGB_SUSPICIOUS_BONUS = 15

def risk_band(score):
    """Map a bounded hybrid score to the project's provisional risk band."""
    if score >= 50:
        return "HIGH"
    if score >= 25:
        return "MEDIUM"
    return "LOW"

def build_hybrid(rule_csv, ml_csv, output_dir):
    """Combine rule and ML predictions without using evaluation labels to score."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rules = pd.read_csv(rule_csv)
    ml = pd.read_csv(ml_csv)

    required_rule = {"journeyId", "risk_score", "risk_category"}
    required_ml = {
        "journeyId", "isolation_forest_flag", "autoencoder_flag",
        "xgboost_predicted_label"
    }
    if missing := required_rule - set(rules.columns):
        raise ValueError(f"Rule output missing columns: {sorted(missing)}")
    if missing := required_ml - set(ml.columns):
        raise ValueError(f"ML output missing columns: {sorted(missing)}")
    if rules["journeyId"].duplicated().any():
        raise ValueError("Rule output contains duplicate journeyId values.")
    if ml["journeyId"].duplicated().any():
        raise ValueError("ML output contains duplicate journeyId values.")

    # Keep only rule/ML operational fields in the merged prediction table.
    # Evaluation labels are excluded from score calculation.
    merged = rules.merge(ml, on="journeyId", how="inner", suffixes=("_rule", "_ml"),
                         validate="one_to_one")
    if merged.empty:
        raise ValueError("No matching journeyId values between rule and ML outputs.")

    merged["rule_component"] = (
        pd.to_numeric(merged["risk_score"], errors="coerce").fillna(0).clip(0, 100)
        * RULE_WEIGHT
    )
    merged["if_component"] = (
        pd.to_numeric(merged["isolation_forest_flag"], errors="coerce").fillna(0).astype(int)
        * IF_BONUS
    )
    merged["reconstruction_component"] = (
        pd.to_numeric(merged["autoencoder_flag"], errors="coerce").fillna(0).astype(int)
        * RECON_BONUS
    )
    merged["xgboost_component"] = (
        merged["xgboost_predicted_label"].eq("SUSPICIOUS").astype(int)
        * XGB_SUSPICIOUS_BONUS
    )

    components = ["rule_component", "if_component",
                  "reconstruction_component", "xgboost_component"]
    merged["hybrid_risk_score"] = merged[components].sum(axis=1).round(2).clip(0, 100)
    merged["hybrid_risk_category"] = merged["hybrid_risk_score"].apply(risk_band)

    def reasons(row):
        found = []
        if row["risk_score"] > 0 and pd.notna(row.get("matched_rule_ids")):
            found.extend(str(row["matched_rule_ids"]).split(";"))
        if int(row["isolation_forest_flag"]) == 1:
            found.append("ML_ISOLATION_FOREST")
        if int(row["autoencoder_flag"]) == 1:
            found.append("ML_RECONSTRUCTION")
        if row["xgboost_predicted_label"] == "SUSPICIOUS":
            found.append("ML_XGBOOST_SUSPICIOUS")
        return "|".join(dict.fromkeys(x for x in found if x and x != "nan"))

    merged["hybrid_reason_codes"] = merged.apply(reasons, axis=1)

    # Operational output: no synthetic ground-truth labels.
    operational_cols = [
        "journeyId", "keycloakUserId", "userRole", "eventDate_rule",
        "event_count", "risk_score", "risk_category", "matched_rule_ids",
        "isolation_forest_anomaly_score", "isolation_forest_flag",
        "autoencoder_reconstruction_error", "autoencoder_flag",
        "xgboost_predicted_label", "rule_component", "if_component",
        "reconstruction_component", "xgboost_component",
        "hybrid_risk_score", "hybrid_risk_category", "hybrid_reason_codes"
    ]
    operational_cols = [c for c in operational_cols if c in merged.columns]
    operational = merged[operational_cols].rename(columns={"eventDate_rule": "journey_start_utc"})
    operational.to_csv(out / "hybrid_test_predictions.csv", index=False)

    # Evaluation-only output: synthetic label is present for offline analysis only.
    # When both inputs contain the label, pandas applies suffixes; use the rule-side
    # copy solely for evaluation and never as a scoring input.
    label_col = "evaluation_label_rule" if "evaluation_label_rule" in merged.columns else (
        "evaluation_label" if "evaluation_label" in merged.columns else None
    )
    eval_base = ["journeyId", "hybrid_risk_score", "hybrid_risk_category",
                 "risk_score", "risk_category", "isolation_forest_flag",
                 "autoencoder_flag", "xgboost_predicted_label"]
    if label_col:
        eval_base.insert(1, label_col)
    evaluation = merged[[c for c in eval_base if c in merged.columns]].copy()
    if label_col:
        evaluation = evaluation.rename(columns={label_col: "evaluation_label"})
    evaluation.to_csv(out / "hybrid_test_evaluation_only.csv", index=False)

    summary = {
        "scope": "Chronological test partition only; ML output contains 150 journeys",
        "hybrid_formula": (
            "0.60 * rule risk score + 15 * Isolation Forest flag "
            "+ 10 * reconstruction flag + 15 * (XGBoost predicts SUSPICIOUS)"
        ),
        "weights_are_provisional": True,
        "journeys_scored": int(len(operational)),
        "risk_distribution": operational["hybrid_risk_category"].value_counts().to_dict(),
        "mean_hybrid_score": round(float(operational["hybrid_risk_score"].mean()), 3),
        "max_hybrid_score": round(float(operational["hybrid_risk_score"].max()), 3),
        "matched_rule_and_ml_journeys": int(len(merged)),
        "rule_only_journeys_not_scored": int(len(rules) - len(merged)),
        "note": (
            "Do not treat these bands as calibrated fraud probabilities. "
            "Synthetic evaluation labels are excluded from the operational score."
        )
    }
    if label_col:
        counts = pd.crosstab(merged[label_col], merged["hybrid_risk_category"])
        summary["evaluation_label_vs_hybrid_band"] = {
            str(idx): {str(k): int(v) for k, v in row.items()}
            for idx, row in counts.to_dict(orient="index").items()
        }
        summary["suspicious_in_medium_or_high"] = int(
            ((merged[label_col] == "SUSPICIOUS") &
             (merged["hybrid_risk_category"].isin(["MEDIUM", "HIGH"]))).sum()
        )
        summary["suspicious_total_in_test"] = int((merged[label_col] == "SUSPICIOUS").sum())

    with open(out / "hybrid_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rules", default="results/rule_alerts_by_journey.csv")
    parser.add_argument("--ml", default="results/ml_test_predictions.csv")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    build_hybrid(args.rules, args.ml, args.output_dir)
