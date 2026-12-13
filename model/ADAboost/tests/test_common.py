import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import evaluate, read_template, walk_forward_splits
from rebound import preopen_market_return, rebound_predictions
from train import select_threshold, training_weights


class CommonTests(unittest.TestCase):
    def test_template_keeps_string_ids_and_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "template.csv"
            pd.DataFrame({"id": ["001", "002"], "2026-11-19": [0, 0]}).to_csv(path, index=False)
            result = read_template(path)
            self.assertEqual(result["id"].tolist(), ["001", "002"])
            pd.DataFrame({"id": ["001", "001"], "2026-11-19": [0, 0]}).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "unique"):
                read_template(path)

    def test_walk_forward_is_ordered_and_test_is_untouched(self):
        dates = pd.bdate_range("2026-01-01", periods=30)
        splits, test_start = walk_forward_splits(
            list(dates) * 3, folds=2, valid_days=4, test_days=5, min_train_days=10,
        )
        self.assertEqual(test_start, dates[-5])
        self.assertLess(splits[0]["train_end"], splits[0]["valid_start"])
        self.assertLess(splits[0]["valid_end"], splits[1]["valid_start"])
        self.assertLess(splits[1]["valid_end"], test_start)

    def test_official_score(self):
        frame = pd.DataFrame({
            "date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "intraday_return": [0.02, -0.01],
        })
        result = evaluate(frame, np.array([1, 0]))
        self.assertAlmostEqual(result["score"], 0.015)
        self.assertEqual(result["accuracy"], 1.0)

    def test_recent_weights_use_local_training_end_and_calendar_days(self):
        dates = pd.Series(pd.to_datetime(["2026-11-19", "2026-11-05", "2026-11-06", "2026-10-22"]))
        weights = training_weights(dates, recent_weight=2)
        np.testing.assert_allclose(weights, [4 / 3, 2 / 3, 4 / 3, 2 / 3])
        np.testing.assert_allclose(training_weights(dates, recent_weight=1), np.ones(4))
        np.testing.assert_allclose(training_weights(dates.iloc[1:], recent_weight=2), [1.2, 1.2, 0.6])

    def test_threshold_selection_matches_inference_and_keeps_ties_together(self):
        frame = pd.DataFrame({
            "date": pd.to_datetime(["2026-01-01"] * 5),
            "intraday_return": [0.01, 0.01, 0.01, -0.30, -0.01],
        })
        probabilities = np.array([0.8, 0.4, 0.4, 0.4, 0.2])
        threshold, accuracy, up_rate = select_threshold(frame, probabilities)
        prediction = (probabilities >= threshold).astype(int)
        self.assertEqual(threshold, 0.4)
        self.assertEqual(prediction.tolist(), [1, 1, 1, 1, 0])
        result = evaluate(frame, prediction)
        self.assertAlmostEqual(accuracy, result["accuracy"])
        self.assertLess(result["score"], result["all_down_score"])
        self.assertEqual(up_rate, 0.8)

    def test_rebound_needs_a_valid_preopen_level_for_the_prediction_day(self):
        with tempfile.TemporaryDirectory() as folder:
            history, live = (Path(folder) / name for name in ("history", "live"))
            for directory in (history, live):
                (directory / "global").mkdir(parents=True)
            pd.DataFrame({"date": ["2026-11-13", "2026-11-16", "2026-11-17"],
                          "^GSPC": [100, 97, 93]}).to_csv(history / "global/global_data.csv", index=False)
            pd.DataFrame({"date": ["2026-11-17", "2026-11-19"],
                          "^GSPC": [-1, 90]}).to_csv(live / "global/global_data.csv", index=False)
            frame = pd.DataFrame({
                "date": pd.to_datetime(["2026-11-16", "2026-11-17", "2026-11-18"]),
                "feature_date": pd.to_datetime(["2026-11-13", "2026-11-16", "2026-11-17"]),
            })
            market_return = preopen_market_return(frame, history, live)
            np.testing.assert_allclose(market_return, [-0.03, np.nan, np.nan])
            self.assertEqual(rebound_predictions(market_return).tolist(), [1, 0, 0])


if __name__ == "__main__":
    unittest.main()
