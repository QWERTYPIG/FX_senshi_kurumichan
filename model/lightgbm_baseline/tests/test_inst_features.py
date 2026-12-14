"""Institutional flow features: causal join, market aggregation, us_inst train/predict."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

MODEL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL))
from features import build_dataset
from inst_features import COLUMNS, INST_FEATURES, add_inst_features, inst_coverage
from us_features import SYMBOLS, model_features


def stock_frame(dates, seed):
    rng = np.random.default_rng(seed)
    prices = 100 + np.cumsum(rng.normal(0, 1, len(dates)))
    frame = pd.DataFrame({"date": dates, "etl:adj_open": prices, "etl:adj_close": prices + rng.normal(0, 1, len(dates)),
                          "etl:adj_high": prices + 3, "etl:adj_low": prices - 3,
                          "price:成交股數": rng.integers(1000, 2000, len(dates)).astype(float)})
    for key, column in COLUMNS.items():
        frame[column] = 30 + rng.normal(0, 0.1, len(dates)) if key == "hold" else rng.normal(0, 200, len(dates))
    return frame


def write_market(root, dates, split):
    for directory in ("live/market", "history/market"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    for seed, stock in enumerate(("1111", "2222")):
        raw = stock_frame(dates, seed)
        raw.iloc[:split].to_csv(root / "history/market" / f"{stock}.csv", index=False)
        raw.iloc[split:].to_csv(root / "live/market" / f"{stock}.csv", index=False)


class InstFeatureTests(unittest.TestCase):
    def test_features_are_causal_and_market_weighted(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            dates = pd.bdate_range("2026-08-03", periods=40)
            write_market(root, dates, 30)
            live, history = root / "live", root / "history"
            frame = add_inst_features(build_dataset(live, ["1111", "2222"], history_dir=history),
                                      live, ["1111", "2222"], history)
            target = dates[30]
            before = frame.loc[frame["date"].eq(target)].reset_index(drop=True)
            self.assertTrue(inst_coverage(before).all())
            # Changing the target day itself (and later days) must not change its features.
            for stock in ("1111", "2222"):
                path = live / "market" / f"{stock}.csv"
                raw = pd.read_csv(path, parse_dates=["date"])
                raw.loc[raw["date"].ge(target), list(COLUMNS.values())] *= -7
                raw.to_csv(path, index=False)
            after = add_inst_features(build_dataset(live, ["1111", "2222"], history_dir=history),
                                      live, ["1111", "2222"], history)
            after = after.loc[after["date"].eq(target)].reset_index(drop=True)
            pd.testing.assert_frame_equal(before[INST_FEATURES], after[INST_FEATURES])
            # mkt_foreign_1 is the traded-value weighted foreign flow of the source date.
            source = dates[29]
            rows = [pd.concat([pd.read_csv(history / "market" / f"{s}.csv"), pd.read_csv(live / "market" / f"{s}.csv")])
                    for s in ("1111", "2222")]
            rows = [r.loc[pd.to_datetime(r["date"]).eq(source)].iloc[0] for r in rows]
            value = [r["price:成交股數"] * r["etl:adj_close"] for r in rows]
            expected = sum(r[COLUMNS["foreign"]] * r["etl:adj_close"] for r in rows) / sum(value)
            self.assertAlmostEqual(before["mkt_foreign_1"].iloc[0], expected)
            row = rows[0]
            self.assertAlmostEqual(before.loc[before["stock_id"].astype(str).eq("1111"), "inst_foreign_1"].iloc[0],
                                   row[COLUMNS["foreign"]] / row["price:成交股數"])

    def test_us_inst_model_trains_and_predicts(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            dates = pd.bdate_range("2026-08-03", periods=60)
            write_market(root, dates, 50)
            us = root / "us"
            (us / "prices").mkdir(parents=True)
            us_dates = pd.bdate_range(dates[0] - pd.Timedelta(days=70), dates[-1])
            values = np.arange(len(us_dates), dtype=float) + 100
            for symbol in SYMBOLS:
                pd.DataFrame({"date": us_dates, "stock_id": symbol, "Open": values - 1, "High": values + 1,
                              "Low": values - 2, "Close": values, "Adj_Close": values,
                              "Volume": values * 100}).to_csv(us / "prices" / f"{symbol}.csv", index=False)
            template = root / "template.csv"
            pd.DataFrame({"id": ["2222"], "2026-10-01": [0]}).to_csv(template, index=False)
            artifacts = root / "artifacts"
            common = ["--data-dir", str(root / "live"), "--history-dir", str(root / "history"),
                      "--us-data-dir", str(us), "--artifacts-dir", str(artifacts)]
            trained = subprocess.run([sys.executable, str(MODEL / "train.py"), *common, "--feature-set", "us_inst",
                                      "--stock-template", str(template), "--cv-folds", "2", "--valid-days", "3",
                                      "--test-days", "3", "--early-stop-days", "3", "--min-train-days", "10"],
                                     capture_output=True, text=True)
            self.assertEqual(trained.returncode, 0, trained.stdout + trained.stderr)
            metadata = json.loads((artifacts / "metadata.json").read_text())
            self.assertEqual(metadata["feature_set"], "us_inst")
            self.assertEqual(metadata["features"], model_features("us_inst"))
            self.assertEqual(metadata["inst_feature_version"], 1)
            output = root / "prediction.csv"
            next_date = (dates[-1] + pd.offsets.BDay(1)).strftime("%Y-%m-%d")
            result = subprocess.run([sys.executable, str(MODEL / "predict.py"), *common, "--output", str(output),
                                     "--date", next_date], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            prediction = pd.read_csv(output, dtype={"id": str})
            self.assertEqual(prediction["id"].tolist(), ["2222"])
            self.assertTrue(prediction[next_date].isin([0, 1]).all())


if __name__ == "__main__":
    unittest.main()
