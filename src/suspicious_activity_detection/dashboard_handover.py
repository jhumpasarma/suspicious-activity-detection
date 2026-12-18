#!/usr/bin/env python
"""Dashboard handover workbook generator.

Reads the synthetic dataset, saved results, and reports to create an Excel workbook.

Usage:
    python -m suspicious_activity_detection.dashboard_handover
    python -m suspicious_activity_detection.dashboard_handover --project-dir . --output results/dashboard_handover.xlsx

Dependencies:
    pandas, openpyxl
"""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
from typing import Any
import pandas as pd
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.formatting.rule import FormulaRule

def read_json(path: Path) -> dict:
    """Load a JSON object when present, otherwise return an empty mapping."""
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def read_csv(path: Path) -> pd.DataFrame:
    """Load a CSV when present, otherwise return an empty frame."""
    return pd.read_csv(path) if path.exists() else pd.DataFrame()

def flatten_dict(obj: Any, prefix: str = "") -> list[dict]:
    """Flatten nested JSON values into metric/value rows for spreadsheet export."""
    rows = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, (dict, list)):
                rows.extend(flatten_dict(v, key))
            else:
                rows.append({"metric_or_field": key, "value": v})
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            rows.extend(flatten_dict(v, f"{prefix}[{i}]"))
    else:
        rows.append({"metric_or_field": prefix, "value": obj})
    return rows

def safe_sheet(name: str, used: set[str]) -> str:
    """Return a unique, Excel-compatible worksheet name."""
    name = re.sub(r"[\[\]\:\*\?\/\\]", "_", name)[:31] or "Data"
    base, candidate, n = name, name, 1
    while candidate in used:
        suffix = f"_{n}"
        candidate = base[:31-len(suffix)] + suffix
        n += 1
    used.add(candidate)
    return candidate

def make_summary(audit: dict, hybrid_summary: dict, ml_metrics: dict,
                 rule_df: pd.DataFrame, ml_df: pd.DataFrame,
                 hybrid_df: pd.DataFrame, eval_df: pd.DataFrame) -> pd.DataFrame:
    """Create the workbook's concise cross-pipeline summary."""
    items = []
    def add(section, metric, value, note=""):
        items.append({"section": section, "metric": metric, "value": value, "interpretation_or_scope": note})
    add("Dataset", "Event rows", audit.get("rows", ""), "Source dataset row count")
    add("Dataset", "Columns", audit.get("columns", ""), "Source dataset column count")
    add("Dataset", "Distinct users", audit.get("distinct_users", ""), "")
    add("Dataset", "Distinct journeys", int(rule_df["journeyId"].nunique()) if "journeyId" in rule_df else "", "Rule engine output scope")
    add("Dataset", "Distinct non-null sessions", audit.get("distinct_non_null_sessions", ""), "")
    add("Dataset", "Rows with missing sessionId", audit.get("session_id_null_rows", ""), "")
    add("Dataset", "Distinct devices", audit.get("distinct_devices", ""), "Low device cardinality; interpret shared-device rules cautiously")
    add("Dataset", "Distinct location groups", audit.get("distinct_location_groups", ""), "Synthetic categorical groups, not GPS coordinates")
    add("Dataset", "Date range start UTC", audit.get("date_min_utc", ""), "")
    add("Dataset", "Date range end UTC", audit.get("date_max_utc", ""), "")
    add("Rule engine", "Journeys scored", len(rule_df), "Rule engine output")
    if "risk_category" in rule_df:
        for band, count in rule_df["risk_category"].value_counts().items():
            add("Rule engine", f"{band} journeys", int(count), "All rule-engine journeys")
    add("ML", "Test journeys", len(ml_df), "Chronological test partition")
    for model_key, label in [("isolation_forest","Isolation Forest"),("autoencoder","MLP reconstruction baseline"),("xgboost_synthetic_label_experiment","XGBoost synthetic-label experiment")]:
        m = ml_metrics.get(model_key, {})
        if m:
            for metric in ["precision","recall","f1","accuracy","flagged","test_rows"]:
                if metric in m:
                    add("ML", f"{label} — {metric}", m[metric], "Test-set metric; see ML Metrics sheet")
    add("Hybrid", "Journeys scored", hybrid_summary.get("journeys_scored", len(hybrid_df)), hybrid_summary.get("scope",""))
    add("Hybrid", "Rule-only journeys not scored by hybrid", hybrid_summary.get("rule_only_journeys_not_scored", ""), "Coverage gap: hybrid currently scores test partition only")
    add("Hybrid", "Mean hybrid score", hybrid_summary.get("mean_hybrid_score", ""), "Weighted risk score, not probability")
    add("Hybrid", "Maximum hybrid score", hybrid_summary.get("max_hybrid_score", ""), "")
    for band, count in hybrid_summary.get("risk_distribution", {}).items():
        add("Hybrid", f"{band} hybrid journeys", count, "Hybrid test subset only")
    if not eval_df.empty and {"evaluation_label","hybrid_risk_category"}.issubset(eval_df.columns):
        add("Evaluation", "Evaluation rows", len(eval_df), "Synthetic labels; test subset only")
        add("Evaluation", "Suspicious journeys in test", int((eval_df["evaluation_label"]=="SUSPICIOUS").sum()), "")
        add("Evaluation", "Suspicious journeys in MEDIUM/HIGH", int(((eval_df["evaluation_label"]=="SUSPICIOUS") & eval_df["hybrid_risk_category"].isin(["MEDIUM","HIGH"])).sum()), "")
    return pd.DataFrame(items)

def binary_metrics(actual: pd.Series, predicted: pd.Series) -> dict:
    """Calculate binary classification metrics and confusion-matrix counts."""
    actual = actual.astype(int); predicted = predicted.astype(int)
    tp = int(((actual==1)&(predicted==1)).sum())
    tn = int(((actual==0)&(predicted==0)).sum())
    fp = int(((actual==0)&(predicted==1)).sum())
    fn = int(((actual==1)&(predicted==0)).sum())
    precision = tp/(tp+fp) if tp+fp else 0.0
    recall = tp/(tp+fn) if tp+fn else 0.0
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
    accuracy = (tp+tn)/(tp+tn+fp+fn) if tp+tn+fp+fn else 0.0
    return {"accuracy":accuracy,"precision":precision,"recall":recall,"f1":f1,"TP":tp,"TN":tn,"FP":fp,"FN":fn}

def main():
    """Read project artifacts and write a formatted handover workbook."""
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--project-dir", default=".",
        help="Project root containing data/, docs/, and results/"
    )
    ap.add_argument("--output", default="results/dashboard_handover.xlsx", help="Output Excel workbook path")
    args = ap.parse_args()
    root = Path(args.project_dir).resolve()
    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = root / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    outputs = root / "results"

    raw = read_csv(root / "data" / "synthetic" / "suspicious_activity_events.csv")
    audit = read_json(outputs / "data_audit.json")
    hybrid_summary = read_json(outputs / "hybrid_summary.json")
    ml_metrics = read_json(outputs / "ml_metrics.json")
    rule_df = read_csv(outputs / "rule_alerts_by_journey.csv")
    ml_df = read_csv(outputs / "ml_test_predictions.csv")
    hybrid_df = read_csv(outputs / "hybrid_test_predictions.csv")
    eval_df = read_csv(outputs / "hybrid_test_evaluation_only.csv")
    signal_df = read_csv(outputs / "rule_signal_counts.csv")
    label_band_df = read_csv(outputs / "evaluation_label_vs_risk_band.csv")

    if raw.empty:
        raise FileNotFoundError(
            f"Dataset not found or empty: "
            f"{root / 'data' / 'synthetic' / 'suspicious_activity_events.csv'}"
        )
    if rule_df.empty:
        raise FileNotFoundError(f"Rule output not found or empty: {outputs / 'rule_alerts_by_journey.csv'}")

    # Test-subset comparison: MEDIUM/HIGH are treated as positive alerts.
    compare_rows = []
    if not eval_df.empty and {"journeyId","evaluation_label","hybrid_risk_category"}.issubset(eval_df.columns):
        rule_test = rule_df[["journeyId","risk_category"]].drop_duplicates("journeyId")
        comp = eval_df.merge(rule_test, on="journeyId", how="left", suffixes=("_hybrid","_rule"))
        actual = (comp["evaluation_label"] == "SUSPICIOUS").astype(int)
        for name, pred_col in [("Rules only","risk_category_rule"),("Hybrid","hybrid_risk_category")]:
            if pred_col not in comp.columns and pred_col == "risk_category_rule":
                pred_col = "risk_category"
            predicted = comp[pred_col].isin(["MEDIUM","HIGH"]).astype(int)
            metrics = binary_metrics(actual, predicted)
            compare_rows.append({"model":name, "positive_definition":"MEDIUM or HIGH risk = alert", **metrics,
                                 "test_rows":len(comp), "label_source":"Synthetic evaluation labels"})
    comparison_df = pd.DataFrame(compare_rows)

    # Flatten model metrics and useful detailed sheets.
    ml_metric_rows = []
    split = ml_metrics.get("split", {})
    for key, value in split.items():
        if isinstance(value, dict):
            for subkey, subval in value.items():
                ml_metric_rows.append({"model_or_section":"Split", "metric":f"{key}.{subkey}", "value":json.dumps(subval) if isinstance(subval,(dict,list)) else subval})
        else:
            ml_metric_rows.append({"model_or_section":"Split", "metric":key, "value":value})
    for model in ["isolation_forest","autoencoder","xgboost_synthetic_label_experiment"]:
        for row in flatten_dict(ml_metrics.get(model,{}), model):
            ml_metric_rows.append({"model_or_section":model, **row})
    ml_metric_df = pd.DataFrame(ml_metric_rows)

    xgb = ml_metrics.get("xgboost_synthetic_label_experiment", {})
    classes = xgb.get("classes", [])
    cm = xgb.get("confusion_matrix", [])
    cm_df = pd.DataFrame(cm, columns=[f"Predicted_{c}" for c in classes]) if cm and classes else pd.DataFrame()
    if not cm_df.empty:
        cm_df.insert(0, "Actual_class", classes[:len(cm_df)])
    fi = xgb.get("feature_importance_top15", [])
    fi_df = pd.DataFrame(fi, columns=["feature","importance"]) if fi else pd.DataFrame()

    event_counts = audit.get("event_counts", {})
    event_df = pd.DataFrame([{"event_name":k,"event_count":v} for k,v in event_counts.items()])
    outcome_df = pd.DataFrame([{"outcome":k,"event_count":v} for k,v in audit.get("outcome_counts",{}).items()])
    scenario_df = pd.DataFrame([{"scenario_type":k,"event_count":v} for k,v in audit.get("scenario_type_counts",{}).items()])
    labels_df = pd.DataFrame([{"evaluation_label":k,"journey_count":v} for k,v in audit.get("scenario_label_counts_journey_level",{}).items()])
    missing_df = pd.DataFrame([{"column":k,"missing_percent":v} for k,v in audit.get("missing_percent",{}).items()])
    caution_df = pd.DataFrame({"data_caution":[*audit.get("cautions",[]), *ml_metrics.get("limitations",[])]})
    formula_df = pd.DataFrame([
        {"component":"Rule risk component","formula":"0.60 × rule risk score","weight_or_multiplier":0.60},
        {"component":"Isolation Forest","formula":"15 × Isolation Forest flag","weight_or_multiplier":15},
        {"component":"MLP reconstruction","formula":"10 × reconstruction flag","weight_or_multiplier":10},
        {"component":"XGBoost","formula":"15 × indicator(XGBoost predicts SUSPICIOUS)","weight_or_multiplier":15},
        {"component":"LOW band","formula":"Hybrid score < 25","weight_or_multiplier":""},
        {"component":"MEDIUM band","formula":"25 ≤ hybrid score < 50","weight_or_multiplier":""},
        {"component":"HIGH band","formula":"Hybrid score ≥ 50","weight_or_multiplier":""},
    ])
    readme_text = (root/"README.md").read_text(encoding="utf-8") if (root/"README.md").exists() else ""
    report_sheets = {}
    for fn in ["milestone-1-rule-baseline.md","milestone-2-ml-baseline.md"]:
        p=root/"docs"/"reports"/fn
        if p.exists():
            report_sheets[fn.replace(".md","")] = pd.DataFrame({"report_text":p.read_text(encoding="utf-8").splitlines()})
    if readme_text:
        report_sheets["README"] = pd.DataFrame({"project_readme":readme_text.splitlines()})

    sheets = [
        ("Executive Summary", make_summary(audit,hybrid_summary,ml_metrics,rule_df,ml_df,hybrid_df,eval_df)),
        ("Rule vs Hybrid Metrics", comparison_df),
        ("Dataset Audit", pd.DataFrame([{"field":k,"value":json.dumps(v) if isinstance(v,(dict,list)) else v} for k,v in audit.items() if k not in ["event_counts","outcome_counts","scenario_label_counts_event_level","scenario_label_counts_journey_level","scenario_type_counts","module_counts","missing_percent","cautions"]])),
        ("Event Distribution", event_df),
        ("Outcome Distribution", outcome_df),
        ("Scenario Distribution", scenario_df),
        ("Journey Label Counts", labels_df),
        ("Missingness", missing_df),
        ("Data Cautions", caution_df),
        ("Rule Signal Counts", signal_df),
        ("Rule Label vs Risk", label_band_df),
        ("Rule Journey Detail", rule_df),
        ("ML Metrics", ml_metric_df),
        ("XGB Confusion Matrix", cm_df),
        ("XGB Feature Importance", fi_df),
        ("ML Test Predictions", ml_df),
        ("Hybrid Formula", formula_df),
        ("Hybrid Summary", pd.DataFrame(flatten_dict(hybrid_summary))),
        ("Hybrid Predictions", hybrid_df),
        ("Hybrid Evaluation", eval_df),
        ("Raw Event Data", raw),
    ]
    sheets.extend(report_sheets.items())

    used=set()
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        for name, df in sheets:
            if df is None or df.empty:
                df = pd.DataFrame({"information":["No source data available for this sheet in the supplied project outputs."]})
            df.to_excel(writer, sheet_name=safe_sheet(name,used), index=False)
        # Build a field dictionary for every exported sheet/column.
        dict_rows=[]
        for name, df in sheets:
            if df is None: continue
            for col in df.columns:
                desc = {
                    "journeyId":"Synthetic journey grouping identifier.",
                    "evaluation_label":"Synthetic ground-truth label used only for offline evaluation; not a production incident label.",
                    "scenario_type":"Synthetic scenario metadata; not a model input.",
                    "risk_score":"Rule-engine weighted risk score.",
                    "risk_category":"Rule-engine LOW/MEDIUM/HIGH band.",
                    "hybrid_risk_score":"Combined weighted hybrid risk score; not a calibrated probability.",
                    "hybrid_risk_category":"Hybrid LOW/MEDIUM/HIGH risk band.",
                    "matched_rule_ids":"Rule identifiers triggered for the journey.",
                    "hybrid_reason_codes":"Human-readable reasons/signals contributing to hybrid result.",
                    "isolation_forest_flag":"Binary anomaly flag from Isolation Forest.",
                    "autoencoder_flag":"Binary reconstruction-error flag from MLP reconstruction baseline.",
                    "xgboost_predicted_label":"XGBoost class prediction trained against synthetic labels.",
                    "keycloakUserId":"User identifier; protect/mask in dashboard access.",
                    "deviceId":"Device identifier; source data has only four distinct values.",
                    "locationGroup":"Synthetic categorical location group; not GPS coordinates.",
                }.get(str(col), "Source field copied from the named input/output sheet; consult the source report and data dictionary notes.")
                dict_rows.append({"sheet":name,"column":col,"meaning_or_handling":desc})
        pd.DataFrame(dict_rows).to_excel(writer, sheet_name=safe_sheet("Field Dictionary",used), index=False)

        wb=writer.book
        header_fill=PatternFill("solid", fgColor="17365D")
        header_font=Font(color="FFFFFF", bold=True)
        thin=Side(style="thin", color="D9E2F3")
        for ws in wb.worksheets:
            ws.freeze_panes="A2"
            ws.auto_filter.ref=ws.dimensions
            ws.sheet_view.showGridLines=False
            for cell in ws[1]:
                cell.fill=header_fill
                cell.font=header_font
                cell.alignment=Alignment(wrap_text=True, vertical="center")
                cell.border=Border(bottom=thin)
            ws.row_dimensions[1].height=30
            for col_cells in ws.columns:
                values=[len(str(c.value)) if c.value is not None else 0 for c in list(col_cells)[:250]]
                max_len=max(values+[10])
                ws.column_dimensions[get_column_letter(col_cells[0].column)].width=min(max(max_len+2,12),42)
            # Keep long free-text columns readable.
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    if isinstance(cell.value,str) and len(cell.value)>80:
                        cell.alignment=Alignment(wrap_text=True, vertical="top")
            # Conditional highlighting for risk bands.
            headers={c.value:c.column for c in ws[1]}
            for colname in ["risk_category","hybrid_risk_category"]:
                if colname in headers:
                    letter=get_column_letter(headers[colname])
                    rng=f"{letter}2:{letter}{ws.max_row}"
                    ws.conditional_formatting.add(rng, FormulaRule(formula=[f'{letter}2="HIGH"'], fill=PatternFill("solid",fgColor="F4CCCC")))
                    ws.conditional_formatting.add(rng, FormulaRule(formula=[f'{letter}2="MEDIUM"'], fill=PatternFill("solid",fgColor="FCE5CD")))
                    ws.conditional_formatting.add(rng, FormulaRule(formula=[f'{letter}2="LOW"'], fill=PatternFill("solid",fgColor="D9EAD3")))
    print(f"Created dashboard handover workbook: {out_path}")
    print(f"Raw event rows included: {len(raw):,}")
    print(f"Rule journeys included: {len(rule_df):,}")
    print(f"Hybrid test journeys included: {len(hybrid_df):,}")
    print("Note: hybrid outputs cover the ML chronological test subset only; see Executive Summary and Data Cautions.")

if __name__ == "__main__":
    main()
