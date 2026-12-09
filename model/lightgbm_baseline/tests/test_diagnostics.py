import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diagnostics import prediction_warnings, summarize_predictions


class PredictionDiagnosticsTests(unittest.TestCase):
    def test_uniform_direction_can_have_different_raw_predictions(self):
        frame = pd.DataFrame({"date": pd.to_datetime(["2026-11-25"] * 3),
                              "feature_date": pd.to_datetime(["2026-11-18"] * 3), "us_age_days": 5})
        result = summarize_predictions(frame, [0.01, 0.015, 0.02])
        day = result["days"][0]
        self.assertEqual(day["up"], 3)
        self.assertEqual(day["distinct_raw_predictions"], 3)
        self.assertEqual(day["taiwan_max_age_days"], 7)
        self.assertEqual(len(prediction_warnings(day)), 3)

    def test_mixed_output_and_zero_threshold_follow_model_rule(self):
        frame = pd.DataFrame({"date": pd.to_datetime(["2026-11-25"] * 3)})
        result = summarize_predictions(frame, [-0.01, 0, 0.02])
        self.assertEqual(result["uniform_direction_days"], 0)
        self.assertEqual(result["up_predictions"], 1)
        self.assertEqual(result["down_predictions"], 2)
        self.assertEqual(prediction_warnings(result["days"][0]), [])

    def test_nonfinite_prediction_is_an_error_not_silently_down(self):
        frame = pd.DataFrame({"date": pd.to_datetime(["2026-11-25"])})
        with self.assertRaisesRegex(ValueError, "finite"):
            summarize_predictions(frame, [np.nan])


if __name__ == "__main__":
    unittest.main()
