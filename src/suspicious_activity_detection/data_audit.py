from pathlib import Path
import argparse, json
import pandas as pd

REQUIRED = [
    "eventName", "eventDate", "keycloakUserId", "outcome", "sessionId",
    "userRole", "deviceId", "locationGroup", "loginHour",
    "failedEventsPrevious15m", "eventsPrevious1h",
    "isNewDevice", "isNewLocation", "loginHourDeviation",
    "journeyId", "scenario_label", "scenario_type"
]

def audit(path):
    """Validate the event schema and return the loaded frame with an audit report."""
    df = pd.read_csv(path)
    missing_columns = sorted(set(REQUIRED) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    df["eventDate"] = pd.to_datetime(df["eventDate"], utc=True, errors="coerce")
    report = {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "date_min_utc": str(df["eventDate"].min()),
        "date_max_utc": str(df["eventDate"].max()),
        "distinct_users": int(df["keycloakUserId"].nunique()),
        "distinct_non_null_sessions": int(df["sessionId"].nunique()),
        "distinct_devices": int(df["deviceId"].nunique()),
        "distinct_location_groups": int(df["locationGroup"].nunique()),
        "duplicate_full_rows": int(df.duplicated().sum()),
        "duplicate_eventReqId": int(df["eventReqId"].duplicated().sum()) if "eventReqId" in df else None,
        "missing_percent": (df.isna().mean().mul(100).round(2)).to_dict(),
        "event_counts": df["eventName"].value_counts(dropna=False).to_dict(),
        "outcome_counts": df["outcome"].value_counts(dropna=False).to_dict(),
        "scenario_label_counts": df["scenario_label"].value_counts(dropna=False).to_dict(),
        "scenario_type_counts": df["scenario_type"].value_counts(dropna=False).to_dict(),
        "module_counts": df["moduleName"].value_counts(dropna=False).to_dict() if "moduleName" in df else {},
        "session_id_null_rows": int(df["sessionId"].isna().sum()),
        "device_id_null_rows": int(df["deviceId"].isna().sum()),
        "location_group_null_rows": int(df["locationGroup"].isna().sum()),
        "warnings": [
            "scenario_label and scenario_type are evaluation metadata, not model inputs.",
            "Recompute rolling counts and first-seen indicators from chronological history.",
            "locationGroup is a synthetic group, not a verified geographic coordinate.",
            "sessionId is missing on some rows; session rules must handle incomplete lifecycles.",
            "Validate event semantics and duplicate failure representations before production."
        ]
    }
    return df, report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="results/data_audit.json")
    args = ap.parse_args()
    _, report = audit(args.input)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k not in ("missing_percent",)}, indent=2, default=str))
