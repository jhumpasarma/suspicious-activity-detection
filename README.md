# Suspicious Activity Detection

A reproducible research prototype for journey-level suspicious activity detection in synthetic identity and access management (IAM) event logs. It combines transparent rules, unsupervised anomaly detection, a supervised synthetic-label experiment, and an explicitly provisional weighted risk score.

> **Responsible-use notice:** The included data is synthetic and was confirmed by the project owner as fictional and redistributable after removing branded context. It contains no production incident ground truth. Scores and labels are for research and demonstration only; do not use them to make decisions about real people or accounts.

## Problem and motivation

Authentication and session event streams can contain patterns that merit review, such as repeated failures, new devices, or unusual session activity. This project explores how interpretable rules and journey-level ML features can be combined and evaluated without using real user records.

The aim is to make the full methodology inspectable and repeatable—not to claim production detection performance. Synthetic labels encode constructed scenarios, and the reported metrics measure agreement with those labels on a small chronological holdout.

## Objectives and features

- Audit event schema, coverage, missingness, duplicates, and label distributions.
- Reconstruct interpretable event-level signals and aggregate them into journey-level alerts.
- Compare Isolation Forest, an MLP reconstruction baseline, and an XGBoost synthetic-label experiment.
- Combine rule and model outputs with a transparent, bounded journey risk score.
- Keep synthetic labels out of operational rule and hybrid scoring paths.
- Preserve evaluation artifacts and disclose data, validation, and operational limitations.

## Dataset

`data\synthetic\suspicious_activity_events.csv` contains **5,985 synthetic event rows and 43 columns**, grouped into **1,000 journeys**. The audited sample contains 434 fictional user identifiers, 900 non-null session identifiers, four device identifiers, and six synthetic location groups. Session IDs are missing on 2,633 event rows. The event timestamps span 2026-09-01 through 2026-10-30 UTC.

The event types cover credential validation/failure, OTP delivery, session creation/refresh, and logout. Scenario labels are `NORMAL`, `SUSPICIOUS`, or `LEGITIMATE_EXCEPTION`. They and `scenario_type` are evaluation metadata, not rule inputs or unsupervised model features. XGBoost uses `scenario_label` as its supervised target.

Privacy checks found no email-address or credential-pattern matches, and all observed IPv4 values are in RFC1918 private ranges. The data’s user and market context values were generalized to remove branded references. These checks do not replace the project owner’s provenance confirmation; no data-generation script was present in the supplied project.

## Preprocessing and features

- Parse event timestamps as UTC; audit and detection paths drop records without usable timestamps or required grouping identifiers.
- Sort events chronologically before calculating first-seen device/location indicators and rolling failed-login counts.
- Aggregate model features per journey: event count/duration, distinct session/device/location counts, login-hour summaries, weekend share, supplied rolling-count maxima, categorical modes, event-type counts, and outcome counts.
- Exclude user/session/device/journey/tracing identifiers and `scenario_type` from model features. `scenario_label` is retained only as a target/evaluation field.
- Fit numeric imputation/scaling and categorical imputation/one-hot encoding on the training period, then transform the test period. The reserved validation period is not used by the current pipeline.

Some supplied rolling features are accepted as input aggregates, and `loginHourDeviation` is used directly by the time rule. They have not been independently rebuilt from strictly past-only history in the ML pipeline; see [limitations](#limitations).

## Detection rules

The rule engine creates nine Boolean signals and aggregates them to journeys:

| Rule ID | Signal | Implemented condition |
|---|---|---|
| `AUTH-001` | Failed authentication burst | At least five failed login events for a user in the trailing 15 minutes. |
| `GEO-001` | First-seen location group | Location group differs from a location already observed for that user; first-ever observation is baseline. |
| `TIME-001` | Unusual login time | Supplied `loginHourDeviation` is at least 8; this is a proxy, not a recalculated past-only baseline. |
| `DEVICE-001` | First-seen device | Device differs from a device already observed for that user; first-ever observation is baseline. |
| `BEHAVIOUR-001` | Login frequency spike | Daily distinct login journeys exceed 5× the mean of at least three prior active days. |
| `AUTH-002` | Multiple accounts on one device | At least three distinct users share a device in the same hour; candidate signal with known low device cardinality. |
| `AUTH-003` | Incompatible concurrent sessions | Reconstructed complete session intervals overlap for one user at different location groups; incomplete lifecycles are excluded. |
| `BEHAVIOUR-002-ADAPTED` | IAM event frequency spike | Hourly event count exceeds 3× the mean of at least three prior hourly buckets. |
| `BEHAVIOUR-003` | Unusual IAM sequence | At least five refreshes in a journey, or a failed login followed by a successful credential validation. |

These are heuristic indicators, not findings of malicious activity. In the stored baseline, `BEHAVIOUR-001` did not trigger and `AUTH-002` is likely noisy because there are only four device identifiers in the dataset.

## Journey-level weighted risk

For each journey, the engine takes the maximum value of each event-level Boolean signal and adds its rule weight:

| Signal | Weight |
|---|---:|
| Failed login burst | 25 |
| New device | 15 |
| New location | 15 |
| Unusual login time | 10 |
| Login frequency spike | 8 |
| Multiple accounts on one device | 7 |
| Incompatible concurrent sessions | 10 |
| IAM event frequency spike | 5 |
| Unusual IAM sequence | 5 |

The sum is capped at 100. Bands are **LOW** below 25, **MEDIUM** from 25 through 49, and **HIGH** from 50 upward. These are heuristic risk bands, not probabilities.

The hybrid test score is:

```text
0.60 × rule risk score
+ 15 × Isolation Forest flag
+ 10 × reconstruction flag
+ 15 × indicator(XGBoost predicts SUSPICIOUS)
```

The hybrid pipeline writes operational predictions separately from evaluation labels. Its weights and band cutoffs are provisional.

## ML approaches and evaluation

- **Isolation Forest:** Unsupervised fit on the training period; the anomaly threshold is the 95th percentile of training anomaly scores.
- **MLP reconstruction baseline:** `MLPRegressor` with a `(32, 8, 32)` hidden-layer layout is trained to reconstruct the transformed feature matrix. A 95th-percentile training reconstruction-error threshold produces anomaly flags. This is a compact reconstruction baseline, not a production/deep autoencoder.
- **XGBoost:** Three-class supervised comparison using synthetic labels as targets and class-balanced sample weights. Its results are synthetic-label agreement only.

Journeys are ordered by start time and split chronologically **70% / 15% / 15%**: 700 train, 150 validation, and 150 test journeys. The saved metrics are from the latest 150-journey test period (110 `NORMAL`, 33 `SUSPICIOUS`, 7 `LEGITIMATE_EXCEPTION`). The validation period is constructed but is not currently used for threshold tuning or model selection. No random cross-validation is performed.

### Saved test results

For binary rule/hybrid comparisons, `SUSPICIOUS` is positive and both other labels are negative; **MEDIUM or HIGH** is treated as an alert.

| Approach | Accuracy | Precision | Recall | F1 | False positives | False negatives | Scope |
|---|---:|---:|---:|---:|---:|---:|---|
| Rules only | 0.880 | 0.857 | 0.545 | 0.667 | 3 | 15 | 150 test journeys |
| Hybrid | 0.933 | 0.960 | 0.727 | 0.828 | 1 | 9 | Same 150 test journeys |
| Isolation Forest | Not reported | 1.000 | 0.273 | 0.429 | Not stored | Not stored | 9 flagged / 150 |
| MLP reconstruction baseline | Not reported | 0.500 | 0.152 | 0.233 | Not stored | Not stored | 10 flagged / 150 |
| XGBoost, 3-class | 0.880 | — | — | — | — | — | Accuracy; synthetic targets |

XGBoost per-class results are: `NORMAL` F1 0.943 (support 110), `SUSPICIOUS` F1 0.912 (support 33), and `LEGITIMATE_EXCEPTION` F1 0.100 (support 7). The very small exception support is a significant caveat. The full classification report and confusion matrix are in `results\ml_metrics.json`.

The rule engine produced 1,000 journey records: 861 LOW, 126 MEDIUM, and 13 HIGH. On the 150-journey test subset, the hybrid flagged 24 of 33 synthetic suspicious journeys (9 false negatives) and 1 of 117 non-suspicious journeys (1 false positive). The hybrid comparison is encouraging only relative to these constructed labels and this fixed test sample; it is not evidence of real-world performance.

Full saved artifacts and original milestone reports are under `results\` and `docs\reports\`. They are the supplied experiment outputs, not freshly rerun benchmarks. No plot files were present; tables are used to report the available results.

## Installation

Python 3.10 or newer is recommended.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Run the project

Run commands from the repository root in an activated environment:

```powershell
python -m suspicious_activity_detection.data_audit --input data\synthetic\suspicious_activity_events.csv --output results\data_audit.json
python -m suspicious_activity_detection.rule_engine --input data\synthetic\suspicious_activity_events.csv --output results\rule_alerts_by_journey.csv
python -m suspicious_activity_detection.ml_models --input data\synthetic\suspicious_activity_events.csv --output-dir results
python -m suspicious_activity_detection.hybrid_engine --rules results\rule_alerts_by_journey.csv --ml results\ml_test_predictions.csv --output-dir results
python -m suspicious_activity_detection.hybrid_evaluation --input results\hybrid_test_evaluation_only.csv --output-dir results
```

Optionally create an Excel handover workbook (it includes the synthetic raw event table; keep it out of version control):

```powershell
python -m suspicious_activity_detection.dashboard_handover --project-dir . --output results\dashboard_handover.xlsx
```

Run the focused tests after installation:

```powershell
python -m unittest discover -s tests -v
```

## Repository structure

```text
.
├── data/synthetic/             # Confirmed synthetic event data
├── docs/reports/               # Preserved milestone reports
├── notebooks/                  # No notebooks were present in the supplied project
├── results/                    # Saved audit, predictions, metrics, and summaries
├── src/suspicious_activity_detection/
│   ├── data_audit.py
│   ├── rule_engine.py
│   ├── ml_models.py
│   ├── hybrid_engine.py
│   ├── hybrid_evaluation.py
│   └── dashboard_handover.py
├── tests/
├── CONTRIBUTING.md
├── requirements.txt
└── pyproject.toml
```

See [the architecture diagram](docs/architecture.md) for the processing flow.

## Limitations and future work

- Synthetic scenario labels are not reviewed incidents or production ground truth; findings cannot be generalized to operational IAM.
- Only 150 chronological test journeys are evaluated, including just seven legitimate exceptions.
- Device cardinality is four; the shared-device rule may over-alert. Session IDs are absent on a substantial fraction of events, limiting overlap reconstruction.
- `TIME-001` uses a supplied deviation field. Supplied rolling aggregates used in ML features are not independently rebuilt, so leakage and feature provenance need a separate audit.
- Daily login-frequency signals are based on full-day aggregates and then attached to that day’s events; this is not an event-time/streaming evaluation.
- The validation partition is currently unused for tuning; thresholds and weights are provisional and not calibrated to an alert budget.
- Journey aggregation is offline and assumes a completed journey; it does not provide event-by-event real-time detection.
- The MLP reconstruction model is a baseline; the exception class is poorly represented; no external or prospective validation exists.

Future work should add a documented synthetic-data generator, past-only feature generation, validation-period threshold selection, scenario-level error analysis, alert-burden reporting, richer ablations, and independent evaluation on appropriately governed data before any production consideration.

## License status

No license file is included because the project owner has not confirmed the licensing rights for all original code and included material. Confirm those rights before adding a license or publishing under MIT.
