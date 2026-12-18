from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_recall_fscore_support
)
from sklearn.utils.class_weight import compute_sample_weight

def make_journey_features(csv_path):
    """Aggregate events into journey-level model features and evaluation labels."""
    df = pd.read_csv(csv_path)
    df["eventDate"] = pd.to_datetime(df["eventDate"], utc=True, errors="coerce")
    df = df.dropna(subset=["journeyId", "eventDate", "keycloakUserId"]).copy()
    df = df.sort_values("eventDate")

    # Label is target only. It is deliberately not included in X.
    labels = df.groupby("journeyId")["scenario_label"].first()
    timestamps = df.groupby("journeyId")["eventDate"].min()

    parts = []
    for jid, g in df.groupby("journeyId", sort=False):
        row = {
            "journeyId": jid,
            "event_count": len(g),
            "duration_minutes": max(
                0.0, (g["eventDate"].max() - g["eventDate"].min()).total_seconds()/60
            ),
            "distinct_sessions": g["sessionId"].nunique(),
            "distinct_devices": g["deviceId"].nunique(),
            "distinct_locations": g["locationGroup"].nunique(),
            "login_hour_mean": pd.to_numeric(g["loginHour"], errors="coerce").mean(),
            "login_hour_std": pd.to_numeric(g["loginHour"], errors="coerce").std(),
            "weekend_event_share": pd.to_numeric(g["isWeekend"], errors="coerce").mean(),
            "failed_events_15m_max": pd.to_numeric(g["failedEventsPrevious15m"], errors="coerce").max(),
            "events_previous_1h_max": pd.to_numeric(g["eventsPrevious1h"], errors="coerce").max(),
            "userRole": g["userRole"].mode().iloc[0] if not g["userRole"].mode().empty else "UNKNOWN",
            "deviceType": g["deviceType"].mode().iloc[0] if not g["deviceType"].mode().empty else "UNKNOWN",
            "locationGroup": g["locationGroup"].mode().iloc[0] if not g["locationGroup"].mode().empty else "UNKNOWN",
        }
        for name in [
            "LOGIN_CREDENTIALS_VALIDATED", "LOGIN_FAILED", "LOGIN_OTP_SENT",
            "SESSION_CREATED", "SESSION_REFRESHED", "SESSION_LOGOUT",
            "SESSION_LOGOUT_ALL"
        ]:
            row[f"count_{name.lower()}"] = int((g["eventName"] == name).sum())
        row["count_outcome_failure"] = int((g["outcome"] == "FAILURE").sum())
        row["count_outcome_success"] = int((g["outcome"] == "SUCCESS").sum())
        row["count_outcome_sent"] = int((g["outcome"] == "SENT").sum())
        parts.append(row)

    X = pd.DataFrame(parts).set_index("journeyId")
    y = labels.reindex(X.index)
    ts = timestamps.reindex(X.index)
    return X, y, ts


def main(input_csv, output_dir):
    """Train the three baseline approaches and write test predictions/metrics."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    X, y, ts = make_journey_features(input_csv)

    # Strict chronological split: earliest 70% train, next 15% validation,
    # latest 15% test. No random shuffling across time.
    order = ts.sort_values().index
    n = len(order)
    train_ids = order[:int(n*0.70)]
    val_ids = order[int(n*0.70):int(n*0.85)]
    test_ids = order[int(n*0.85):]

    X_train, X_test = X.loc[train_ids], X.loc[test_ids]
    y_train, y_test = y.loc[train_ids], y.loc[test_ids]

    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    prep = ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical)
    ])

    Xtr = prep.fit_transform(X_train)
    Xte = prep.transform(X_test)

    # 1) Isolation Forest: unsupervised. Labels are not used for fitting.
    iso = IsolationForest(
        n_estimators=300, contamination="auto", random_state=42,
        max_samples="auto", n_jobs=-1
    )
    iso.fit(Xtr)
    train_anom = -iso.score_samples(Xtr)
    test_anom = -iso.score_samples(Xte)
    iso_threshold = float(np.quantile(train_anom, 0.95))
    iso_pred = test_anom >= iso_threshold

    # 2) Dense autoencoder-style reconstruction baseline using MLPRegressor.
    # This is a practical sklearn reconstruction model, not a deep production AE.
    ae = MLPRegressor(
        hidden_layer_sizes=(32, 8, 32), activation="relu",
        solver="adam", alpha=1e-4, learning_rate_init=1e-3,
        max_iter=500, early_stopping=True, random_state=42
    )
    ae.fit(Xtr, Xtr)
    train_recon = np.mean((ae.predict(Xtr) - Xtr) ** 2, axis=1)
    test_recon = np.mean((ae.predict(Xte) - Xte) ** 2, axis=1)
    ae_threshold = float(np.quantile(train_recon, 0.95))
    ae_pred = test_recon >= ae_threshold

    # Binary anomaly evaluation: SUSPICIOUS is positive; NORMAL and
    # LEGITIMATE_EXCEPTION are treated as non-suspicious for this diagnostic.
    y_test_binary = (y_test == "SUSPICIOUS").astype(int)
    def binary_metrics(pred, truth):
        """Summarize binary anomaly flags against the synthetic suspicious label."""
        p, r, f, _ = precision_recall_fscore_support(
            truth, pred, average="binary", zero_division=0
        )
        return {
            "precision": float(p), "recall": float(r), "f1": float(f),
            "flagged": int(np.sum(pred)), "test_rows": int(len(truth))
        }

    # 3) XGBoost supervised comparison. Three synthetic classes are the target.
    from xgboost import XGBClassifier

    le = LabelEncoder()
    ytr_enc = le.fit_transform(y_train)
    y_test_encoded = le.transform(y_test)
    xgb = XGBClassifier(
        n_estimators=250, max_depth=3, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9, min_child_weight=2,
        objective="multi:softprob", num_class=len(le.classes_),
        eval_metric="mlogloss", tree_method="hist",
        random_state=42, n_jobs=4
    )
    weights = compute_sample_weight(class_weight="balanced", y=ytr_enc)
    xgb.fit(Xtr, ytr_enc, sample_weight=weights)
    pred_enc = xgb.predict(Xte)
    pred_labels = le.inverse_transform(pred_enc)
    xgb_metrics = {
        "status": "trained",
        "classes": le.classes_.tolist(),
        "accuracy": float(accuracy_score(y_test_encoded, pred_enc)),
        "classification_report": classification_report(
            y_test, pred_labels, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            y_test, pred_labels, labels=le.classes_
        ).tolist(),
        "feature_importance_top15": sorted(
            zip(prep.get_feature_names_out().tolist(), xgb.feature_importances_.tolist()),
            key=lambda z: z[1], reverse=True
        )[:15]
    }

    predictions = pd.DataFrame({
        "journeyId": test_ids,
        "eventDate": ts.loc[test_ids].astype(str).values,
        "evaluation_label": y_test.values,
        "isolation_forest_anomaly_score": test_anom,
        "isolation_forest_flag": iso_pred.astype(int),
        "autoencoder_reconstruction_error": test_recon,
        "autoencoder_flag": ae_pred.astype(int),
    })
    if xgb_metrics.get("status") == "trained":
        predictions["xgboost_predicted_label"] = pred_labels

    predictions.to_csv(out/"ml_test_predictions.csv", index=False)
    metrics = {
        "split": {
            "method": "chronological",
            "train_rows": int(len(train_ids)),
            "validation_rows": int(len(val_ids)),
            "test_rows": int(len(test_ids)),
            "train_label_counts": y_train.value_counts().to_dict(),
            "validation_label_counts": y.loc[val_ids].value_counts().to_dict(),
            "test_label_counts": y_test.value_counts().to_dict()
        },
        "feature_columns": X.columns.tolist(),
        "features_excluded": [
            "scenario_label (target only)", "scenario_type (evaluation metadata)",
            "journeyId (grouping key)", "keycloakUserId (identifier)",
            "sessionId/deviceId raw IDs (identifier leakage risk)", "eventReqId/correlationId/trace IDs"
        ],
        "isolation_forest": {
            "threshold_from_training_95th_percentile": iso_threshold,
            **binary_metrics(iso_pred, y_test_binary)
        },
        "autoencoder": {
            "threshold_from_training_95th_percentile": ae_threshold,
            "training_iterations": int(getattr(ae, "n_iter_", -1)),
            **binary_metrics(ae_pred, y_test_binary)
        },
        "xgboost_synthetic_label_experiment": xgb_metrics,
        "limitations": [
            "All labels are synthetic; supervised XGBoost metrics are not production evidence.",
            "The test set is a chronological holdout, but small synthetic data can still produce unstable estimates.",
            "Features aggregate complete journeys, so this is offline journey classification, not event-by-event real-time prediction.",
            "Thresholds for unsupervised models use the 95th percentile of training anomaly/reconstruction scores; they are not tuned for operational alert capacity.",
            "The supplied derived rolling fields are used as aggregate features and must be independently recomputed from event-time history for a final leakage audit."
        ]
    }
    (out/"ml_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", default="results")
    args = ap.parse_args()
    result = main(args.input, args.output_dir)
    print(json.dumps({
        "split": result["split"],
        "isolation_forest": result["isolation_forest"],
        "autoencoder": result["autoencoder"],
        "xgboost_status": result["xgboost_synthetic_label_experiment"].get("status"),
        "xgboost_accuracy": result["xgboost_synthetic_label_experiment"].get("accuracy")
    }, indent=2))
