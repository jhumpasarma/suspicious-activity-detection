from pathlib import Path
import argparse
import numpy as np
import pandas as pd

WEIGHTS = {
    "failed_login_burst": 25,
    "new_device": 15,
    "new_location": 15,
    "unusual_login_time": 10,
    "login_frequency_spike": 8,
    "multiple_accounts_one_device": 7,
    "incompatible_concurrent_sessions": 10,
    "iam_event_frequency_spike": 5,
    "unusual_iam_sequence": 5,
}

LOGIN_EVENTS = {"LOGIN_CREDENTIALS_VALIDATED", "LOGIN_FAILED"}
def _first_seen_flags(df, key_col, value_col):
    """Past-only first-seen flags. First-ever observation is baseline, not anomaly."""
    result = pd.Series(False, index=df.index)
    seen = {}
    for idx, row in df.sort_values("eventDate").iterrows():
        user, value = row[key_col], row[value_col]
        if pd.isna(user) or pd.isna(value):
            continue
        known = seen.setdefault(user, set())
        if known and value not in known:
            result.loc[idx] = True
        known.add(value)
    return result

def _rolling_failed_counts(df):
    """Count failure events per user in trailing 15 minutes; deduplicate by event row."""
    out = pd.Series(0, index=df.index, dtype="int64")
    auth = df[df["eventName"].isin(LOGIN_EVENTS)].sort_values("eventDate")
    for user, g in auth.groupby("keycloakUserId", sort=False):
        times = []
        for idx, row in g.iterrows():
            t = row["eventDate"]
            times = [x for x in times if t - x <= pd.Timedelta(minutes=15)]
            failed = (row["outcome"] == "FAILURE") or (row["eventName"] == "LOGIN_FAILED")
            if failed:
                times.append(t)
            out.loc[idx] = len(times)
    return out

def _session_overlap_flags(df):
    """
    Conservative overlap detector. Reconstruct intervals from SESSION_CREATED to
    first subsequent logout for each sessionId. Only compare sessions with valid
    start/end and at least one known locationGroup.
    """
    starts, ends = {}, {}
    s = df[df["sessionId"].notna()].sort_values("eventDate")
    for sid, g in s.groupby("sessionId", sort=False):
        created = g[g["eventName"] == "SESSION_CREATED"]
        if created.empty:
            continue
        start_row = created.iloc[0]
        start = start_row["eventDate"]
        after = g[(g["eventDate"] > start) & g["eventName"].isin(["SESSION_LOGOUT", "SESSION_LOGOUT_ALL"])]
        end = after.iloc[0]["eventDate"] if not after.empty else pd.NaT
        starts[sid] = {
            "user": start_row["keycloakUserId"], "start": start, "end": end,
            "location": start_row["locationGroup"]
        }
    flagged_sessions = set()
    by_user = {}
    for sid, v in starts.items():
        by_user.setdefault(v["user"], []).append((sid, v))
    for user, items in by_user.items():
        items.sort(key=lambda z: z[1]["start"])
        for i, (sid_a, a) in enumerate(items):
            if pd.isna(a["end"]):
                continue
            for sid_b, b in items[i+1:]:
                if pd.isna(b["end"]):
                    continue
                overlap = max(a["start"], b["start"]) < min(a["end"], b["end"])
                incompatible = a["location"] != b["location"]
                if overlap and incompatible:
                    flagged_sessions.update([sid_a, sid_b])
    return df["sessionId"].isin(flagged_sessions)

def _journey_sequence_flags(df):
    """Conservative IAM-specific sequence indicators; no synthetic labels used."""
    flags = pd.Series(False, index=df.index)
    for jid, g in df[df["journeyId"].notna()].groupby("journeyId", sort=False):
        g = g.sort_values("eventDate")
        names = g["eventName"].tolist()
        # repeated refresh burst in one journey is a candidate, not proof of misuse
        if names.count("SESSION_REFRESHED") >= 5:
            flags.loc[g.index] = True
        # a failed authentication followed by successful credential validation
        # is recorded as a sequence anomaly as well as an AUTH-001 context.
        has_failure = any(
            (g.iloc[i]["outcome"] == "FAILURE") or names[i] == "LOGIN_FAILED"
            for i in range(len(names))
        )
        has_success_after = False
        if has_failure:
            for i in range(len(names)):
                row = g.iloc[i]
                if row["eventName"] == "LOGIN_CREDENTIALS_VALIDATED" and row["outcome"] == "SUCCESS":
                    if any(
                        (g.iloc[j]["eventName"] == "LOGIN_FAILED" or
                         (g.iloc[j]["eventName"] == "LOGIN_CREDENTIALS_VALIDATED" and g.iloc[j]["outcome"] == "FAILURE"))
                        for j in range(i)
                    ):
                        has_success_after = True
                        break
        if has_success_after:
            flags.loc[g.index] = True
    return flags

def build_alerts(input_csv, output_csv):
    """Build journey-level alerts and write them to ``output_csv``."""
    df = pd.read_csv(input_csv)
    required = [
        "eventName","eventDate","keycloakUserId","outcome","sessionId",
        "userRole","deviceId","locationGroup","loginHour","journeyId"
    ]
    missing = sorted(set(required)-set(df.columns))
    if missing:
        raise ValueError(f"Missing required fields: {missing}")
    df["eventDate"] = pd.to_datetime(df["eventDate"], utc=True, errors="coerce")
    df = df.dropna(subset=["eventDate","keycloakUserId"]).sort_values("eventDate").reset_index(drop=True)

    df["new_device_rule"] = _first_seen_flags(df, "keycloakUserId", "deviceId")
    df["new_location_rule"] = _first_seen_flags(df, "keycloakUserId", "locationGroup")
    df["failed_count_15m_recomputed"] = _rolling_failed_counts(df)
    df["failed_login_burst"] = df["failed_count_15m_recomputed"] >= 5

    # Dataset has loginHourDeviation as an existing derived feature. Keep the
    # rule configurable and explicitly mark it as a supplied-feature proxy.
    if "loginHourDeviation" in df:
        df["unusual_login_time"] = pd.to_numeric(
            df["loginHourDeviation"], errors="coerce"
        ).fillna(0) >= 8
    else:
        df["unusual_login_time"] = False

    # Login frequency: number of distinct journeys per user/day, compared with
    # previous observed days. At least 3 prior active days required.
    df["event_day"] = df["eventDate"].dt.floor("D")
    login_rows = df[df["eventName"].isin(LOGIN_EVENTS)].copy()
    login_rows["is_login"] = (
        (login_rows["eventName"] == "LOGIN_FAILED") |
        ((login_rows["eventName"] == "LOGIN_CREDENTIALS_VALIDATED") &
         (login_rows["outcome"] == "SUCCESS"))
    )
    login_journeys = login_rows[login_rows["is_login"]].drop_duplicates(
        ["keycloakUserId","event_day","journeyId"]
    )
    daily = login_journeys.groupby(["keycloakUserId","event_day"]).size().rename("daily_logins").reset_index()
    daily = daily.sort_values(["keycloakUserId","event_day"])
    daily["prior_days"] = daily.groupby("keycloakUserId")["daily_logins"].transform(
        lambda x: x.shift(1).expanding(min_periods=3).mean()
    )
    daily["login_frequency_spike"] = (
        daily["prior_days"].notna() &
        (daily["daily_logins"] > daily["prior_days"] * 5)
    )
    freq_map = daily.set_index(["keycloakUserId","event_day"])["login_frequency_spike"]
    df["login_frequency_spike"] = [
        bool(freq_map.get((u,d), False)) for u,d in zip(df["keycloakUserId"], df["event_day"])
    ]

    # Rule 9: device/account relationship, 1-hour window; a candidate signal.
    device_user_counts = {}
    for idx, row in df.iterrows():
        key = (row["deviceId"], row["eventDate"].floor("h"))
        device_user_counts.setdefault(key, set()).add(row["keycloakUserId"])
    df["multiple_accounts_one_device"] = [
        len(device_user_counts.get((r.deviceId, r.eventDate.floor("h")), set())) >= 3
        for r in df.itertuples()
    ]

    df["incompatible_concurrent_sessions"] = _session_overlap_flags(df)
    df["iam_event_frequency_spike"] = False
    # Past-only per-user hourly event count vs previous hourly mean; require >=3
    # prior hourly buckets and a 3x increase. Candidate rule only.
    df["hour_bucket"] = df["eventDate"].dt.floor("h")
    hourly = df.groupby(["keycloakUserId","hour_bucket"]).size().rename("n").reset_index()
    hourly = hourly.sort_values(["keycloakUserId","hour_bucket"])
    hourly["baseline"] = hourly.groupby("keycloakUserId")["n"].transform(
        lambda x: x.shift(1).expanding(min_periods=3).mean()
    )
    hourly["spike"] = hourly["baseline"].notna() & (hourly["n"] > hourly["baseline"]*3)
    spike_map = hourly.set_index(["keycloakUserId","hour_bucket"])["spike"]
    df["iam_event_frequency_spike"] = [
        bool(spike_map.get((u,h), False)) for u,h in zip(df["keycloakUserId"],df["hour_bucket"])
    ]
    df["unusual_iam_sequence"] = _journey_sequence_flags(df)

    rule_cols = [
        "failed_login_burst","new_device_rule","new_location_rule","unusual_login_time",
        "login_frequency_spike","multiple_accounts_one_device",
        "incompatible_concurrent_sessions","iam_event_frequency_spike","unusual_iam_sequence"
    ]
    # Roll event-level evidence up to a journey-level alert record.
    agg = {c:"max" for c in rule_cols}
    agg.update({
        "keycloakUserId":"first","userRole":"first","eventDate":"min",
        "deviceId":"first","locationGroup":"first","sessionId":"first",
        "eventName":"count"
    })
    journey = df.groupby("journeyId", dropna=False).agg(agg).rename(columns={"eventName":"event_count"}).reset_index()
    journey = journey.rename(columns={
        "new_device_rule":"new_device",
        "new_location_rule":"new_location"
    })
    score_cols = {
        "failed_login_burst":"failed_login_burst",
        "new_device":"new_device",
        "new_location":"new_location",
        "unusual_login_time":"unusual_login_time",
        "login_frequency_spike":"login_frequency_spike",
        "multiple_accounts_one_device":"multiple_accounts_one_device",
        "incompatible_concurrent_sessions":"incompatible_concurrent_sessions",
        "iam_event_frequency_spike":"iam_event_frequency_spike",
        "unusual_iam_sequence":"unusual_iam_sequence",
    }
    journey["risk_score"] = 0
    for signal, col in score_cols.items():
        journey["risk_score"] += journey[col].fillna(False).astype(int) * WEIGHTS[signal]
    journey["risk_score"] = journey["risk_score"].clip(upper=100)
    journey["risk_category"] = np.select(
        [journey["risk_score"]>=50, journey["risk_score"]>=25],
        ["HIGH","MEDIUM"], default="LOW"
    )
    journey["matched_rule_ids"] = journey.apply(
        lambda r: ";".join([
            rid for col,rid in [
                ("failed_login_burst","AUTH-001"),
                ("new_location","GEO-001"),
                ("unusual_login_time","TIME-001"),
                ("new_device","DEVICE-001"),
                ("login_frequency_spike","BEHAVIOUR-001"),
                ("multiple_accounts_one_device","AUTH-002"),
                ("incompatible_concurrent_sessions","AUTH-003"),
                ("iam_event_frequency_spike","BEHAVIOUR-002-ADAPTED"),
                ("unusual_iam_sequence","BEHAVIOUR-003"),
            ] if bool(r.get(col,False))
        ]), axis=1
    )
    # Keep synthetic labels in output only for offline evaluation, never as rules inputs.
    label_map = df.groupby("journeyId")["scenario_label"].first() if "scenario_label" in df else None
    type_map = df.groupby("journeyId")["scenario_type"].first() if "scenario_type" in df else None
    if label_map is not None:
        journey["evaluation_label"] = journey["journeyId"].map(label_map)
    if type_map is not None:
        journey["evaluation_scenario_type"] = journey["journeyId"].map(type_map)

    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    journey.to_csv(output_csv, index=False)
    return df, journey


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="results/rule_alerts_by_journey.csv")
    args = ap.parse_args()
    events, alerts = build_alerts(args.input, args.output)
    print(f"Processed {len(events):,} events into {len(alerts):,} journey-level records.")
    print(alerts["risk_category"].value_counts().to_string())
    if "evaluation_label" in alerts:
        print("\\nEvaluation-only label distribution:")
        print(alerts["evaluation_label"].value_counts().to_string())
