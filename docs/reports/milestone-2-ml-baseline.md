# Milestone 2 — Synthetic-data ML baseline results

## Chronological split
- Training: 700 journeys
- Validation: 150 journeys
- Test: 150 journeys
- Test labels: {'NORMAL': 110, 'SUSPICIOUS': 33, 'LEGITIMATE_EXCEPTION': 7}

The split is ordered by journey start time (70% / 15% / 15%). `scenario_label` is used only as a target/evaluation label, never as an input feature. `scenario_type`, journey ID, user ID and raw session/device/tracing identifiers are excluded from model inputs.

## Model results on the latest 15% test period

| Model | Test result | Notes |
|---|---:|---|
| Isolation Forest | Precision 1.000; recall 0.273; F1 0.429 | Unsupervised; 95th percentile of training anomaly score used as threshold; flagged 9 / 150 journeys. |
| MLP reconstruction baseline (autoencoder-style) | Precision 0.500; recall 0.152; F1 0.233 | Reconstruction model; 95th percentile training error threshold; flagged 10 / 150 journeys. |
| XGBoost (3-class synthetic target) | Accuracy 0.880 | Supervised experiment; labels are synthetic and not production ground truth. |

## XGBoost per-class results
- NORMAL: precision 0.980, recall 0.909, F1 0.943 (n=110)
- SUSPICIOUS: precision 0.886, recall 0.939, F1 0.912 (n=33)
- LEGITIMATE_EXCEPTION: precision 0.077, recall 0.143, F1 0.100 (n=7)

Confusion matrix (class order: LEGITIMATE_EXCEPTION, NORMAL, SUSPICIOUS):
[[1, 2, 4], [10, 100, 0], [2, 0, 31]]

## Interpretation
1. XGBoost shows promising separation for NORMAL and SUSPICIOUS in this synthetic holdout, but the LEGITIMATE_EXCEPTION class has only seven test journeys and is poorly classified. Its metrics are unstable and should not be treated as evidence of robust exception handling.
2. Isolation Forest is very conservative at the current 95th-percentile threshold: high precision in this small test set, but low recall. A lower threshold would increase alerts and must be selected on validation data against an agreed alert budget.
3. The autoencoder-style reconstruction baseline performs weakly at this threshold. It is a baseline for comparison, not a selected model.
4. These are journey-level offline results. They do not demonstrate event-by-event real-time detection.
5. All labels are synthetic. The XGBoost score is a synthetic-label experiment only. Production acceptance requires authorised real logs and reviewed incident outcomes.

## Next work
- Inspect false positives and false negatives by `scenario_type` on the validation/test sets.
- Recompute all rolling features and login-time deviation from past-only history.
- Validate device token semantics (only four device IDs occur in the supplied file) and session lifecycle reconstruction.
- Tune unsupervised thresholds on validation data at a defined alert budget.
- Compare rules-only, ML-only and combined rule+ML alerts using the same chronological test period.
