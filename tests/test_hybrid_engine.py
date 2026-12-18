import tempfile
import unittest
from pathlib import Path

import pandas as pd

from suspicious_activity_detection.hybrid_engine import build_hybrid


class HybridEngineTests(unittest.TestCase):
    def test_rule_reason_codes_are_split_and_preserved(self):
        rules = pd.DataFrame(
            [
                {
                    "journeyId": "synthetic-journey-1",
                    "risk_score": 40,
                    "risk_category": "MEDIUM",
                    "matched_rule_ids": "AUTH-001;DEVICE-001",
                }
            ]
        )
        ml = pd.DataFrame(
            [
                {
                    "journeyId": "synthetic-journey-1",
                    "isolation_forest_flag": 1,
                    "autoencoder_flag": 0,
                    "xgboost_predicted_label": "NORMAL",
                }
            ]
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            rules_path = Path(temp_dir) / "rules.csv"
            ml_path = Path(temp_dir) / "ml.csv"
            rules.to_csv(rules_path, index=False)
            ml.to_csv(ml_path, index=False)

            build_hybrid(rules_path, ml_path, temp_dir)
            predictions = pd.read_csv(
                Path(temp_dir) / "hybrid_test_predictions.csv"
            )

        self.assertEqual(
            predictions.loc[0, "hybrid_reason_codes"],
            "AUTH-001|DEVICE-001|ML_ISOLATION_FOREST",
        )


if __name__ == "__main__":
    unittest.main()
