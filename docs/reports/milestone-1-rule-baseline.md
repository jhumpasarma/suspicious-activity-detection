# Milestone 1 — Synthetic dataset audit and first rule-engine run

## Data audit
- 5,985 event rows and 43 columns
- 434 distinct users
- 900 distinct non-null sessions; 2,633 rows have no sessionId
- 4 distinct device IDs and 6 location groups
- Time span: 2026-09-01 00:48:00+00:00 to 2026-10-30 15:38:00+00:00
- Duplicate full rows: 0; duplicate eventReqId: 0
- moduleName is constant: {'Login SSO': 5985}

## Event types
eventName
SESSION_REFRESHED              1552
LOGIN_CREDENTIALS_VALIDATED    1459
LOGIN_OTP_SENT                 1074
SESSION_CREATED                 900
SESSION_LOGOUT                  853
LOGIN_FAILED                    100
SESSION_LOGOUT_ALL               47

## Journey-level synthetic labels (evaluation only)
evaluation_label
NORMAL                  700
SUSPICIOUS              250
LEGITIMATE_EXCEPTION     50

## First rule-engine run
- 1,000 journey-level outputs created.
- Risk bands:
risk_category
LOW       861
MEDIUM    126
HIGH       13
- Rule signal counts:
                     rule_signal  journeys_flagged
    multiple_accounts_one_device               321
                      new_device               133
              unusual_login_time               132
                    new_location                87
            unusual_iam_sequence                75
              failed_login_burst                74
       iam_event_frequency_spike                43
incompatible_concurrent_sessions                 2
           login_frequency_spike                 0

## Preliminary comparison with synthetic labels
    evaluation_label  HIGH  LOW  MEDIUM
LEGITIMATE_EXCEPTION     0   47       3
              NORMAL     0  680      20
          SUSPICIOUS    13  134     103

This is a diagnostic comparison only, not a calibrated performance result. The thresholds were not tuned on a held-out validation set. Do not present this as real-world precision/recall.

## Key implementation findings
1. Device cardinality is very low (only four device IDs across the dataset). AUTH-002 is therefore a noisy candidate signal and must be reviewed before it is weighted in a final score.
2. Location groups are synthetic categorical labels, not GPS coordinates. GEO-002 travel-speed logic is not implemented.
3. Session IDs are missing on many event rows. AUTH-003 only flags complete reconstructed intervals and remains conditional.
4. The current TIME-001 implementation uses the supplied `loginHourDeviation >= 8` as a temporary proxy. Recompute this feature using only each user's past history before final evaluation.
5. The current rule engine intentionally keeps `scenario_label` and `scenario_type` out of detection logic. They appear only as `evaluation_` columns in output.
6. BEHAVIOUR-001 did not trigger in this initial run because the current data/window/baseline requirements were not met. This should be investigated, not relaxed automatically.
7. The current output is a first executable baseline. Thresholds and rule definitions will be revised after inspecting false positives and missed synthetic scenarios.

## Next milestone
Build a separate ML feature pipeline, then evaluate Isolation Forest and an Autoencoder without synthetic labels as inputs. XGBoost will be a separate supervised experiment with the three synthetic labels as target classes only, and its results will be clearly marked as synthetic-data results.
