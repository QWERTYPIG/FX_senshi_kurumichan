import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibration import calibration_history, choose_threshold


class CalibrationTests(unittest.TestCase):
    def past(self):
        return pd.DataFrame({"date": pd.to_datetime(["2026-06-01", "2026-06-02"]),
                             "fold": [0, 0], "predicted_return": [-0.0004, -0.0006],
                             "actual_return": [0.01, -0.01]})

    def test_selects_score_and_conservative_tie(self):
        self.assertEqual(choose_threshold(self.past()), -0.0005)
        past = self.past()
        past["actual_return"] = 0
        self.assertEqual(choose_threshold(past), 0)

    def test_rejects_current_and_future_labels(self):
        for start in ["2026-06-01", "2026-06-02"]:
            with self.assertRaisesRegex(ValueError, "strictly earlier"):
                calibration_history(self.past(), start, 1)
        record = calibration_history(self.past(), "2026-06-03", 1)
        self.assertEqual(record["calibration_end"], "2026-06-02")
        self.assertEqual(record["threshold"], -0.0005)

    def test_rejects_invalid_calibration(self):
        with self.assertRaises(ValueError):
            choose_threshold(self.past().iloc[:0])
        past = self.past()
        past.loc[0, "predicted_return"] = float("nan")
        with self.assertRaises(ValueError):
            choose_threshold(past)
