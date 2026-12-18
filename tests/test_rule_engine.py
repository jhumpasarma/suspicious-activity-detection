import tempfile
import unittest
from pathlib import Path

import pandas as pd

from suspicious_activity_detection.rule_engine import build_alerts


class RuleEngineTests(unittest.TestCase):
    def test_five_failures_trigger_auth_001_at_journey_level(self):
        events = pd.DataFrame(
            {
                "eventName": ["LOGIN_FAILED"] * 5,
                "eventDate": pd.date_range(
                    "2026-09-01T10:00:00Z", periods=5, freq="2min"
                ),
                "keycloakUserId": ["synthetic-user-1"] * 5,
                "outcome": ["FAILURE"] * 5,
                "sessionId": [None] * 5,
                "userRole": ["BUYER"] * 5,
                "deviceId": ["synthetic-device-1"] * 5,
                "locationGroup": ["SYNTHETIC-LOCATION-1"] * 5,
                "loginHour": [10] * 5,
                "journeyId": ["synthetic-journey-1"] * 5,
            }
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "events.csv"
            output_path = Path(temp_dir) / "alerts.csv"
            events.to_csv(input_path, index=False)

            _, alerts = build_alerts(input_path, output_path)

        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts.loc[0, "risk_score"], 25)
        self.assertEqual(alerts.loc[0, "risk_category"], "MEDIUM")
        self.assertEqual(alerts.loc[0, "matched_rule_ids"], "AUTH-001")


if __name__ == "__main__":
    unittest.main()
