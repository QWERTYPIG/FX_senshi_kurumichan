"""Institutional-investor flow features (feature set "us_inst").

Each row describes flows published after its source date's close. Like
features.py, a target date only receives rows from strictly earlier dates: the
features are joined on (stock_id, feature_date), and feature_date is already the
latest valid trading date before the target date.

Market-wide columns (mkt_*) aggregate every stock in the universe, weighted by
traded value, so prediction must pass the full training universe, not only the
50 target stocks.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from features import load_stock_history

INST_FEATURE_VERSION = 1
COLUMNS = {
    "foreign": "institutional_investors_trading_summary:外陸資買賣超股數(不含外資自營商)",
    "trust": "institutional_investors_trading_summary:投信買賣超股數",
    "dealer_self": "institutional_investors_trading_summary:自營商買賣超股數(自行買賣)",
    "dealer_hedge": "institutional_investors_trading_summary:自營商買賣超股數(避險)",
    "hold": "foreign_investors_shareholding:全體外資及陸資持股比率",
}
STOCK_FEATURES = ["inst_foreign_1", "inst_foreign_5", "inst_trust_1", "inst_trust_5", "inst_dealer_5",
                  "inst_total_20", "hold_chg_1", "hold_chg_5"]
MARKET_FEATURES = ["mkt_foreign_1", "mkt_foreign_5", "mkt_trust_1", "mkt_total_5"]
INST_FEATURES = STOCK_FEATURES + MARKET_FEATURES
PRICES = ["etl:adj_open", "etl:adj_close", "etl:adj_high", "etl:adj_low"]


def stock_flow_features(path, history_path=None):
    df = load_stock_history(path, history_path)
    missing = [column for column in COLUMNS.values() if column not in df]
    if missing:
        raise ValueError(f"{path.stem}: missing institutional columns {missing}")
    for name in PRICES + ["price:成交股數", *COLUMNS.values()]:
        df[name] = pd.to_numeric(df[name], errors="coerce")
    # Same row filter as features.stock_features, so feature_date values match.
    df = df.loc[df[PRICES].gt(0).all(axis=1) & df["price:成交股數"].ge(0)].reset_index(drop=True)
    volume, close = df["price:成交股數"], df["etl:adj_close"]
    foreign, trust = df[COLUMNS["foreign"]], df[COLUMNS["trust"]]
    dealer = df[COLUMNS["dealer_self"]] + df[COLUMNS["dealer_hedge"]]
    total = foreign + trust + dealer
    hold = df[COLUMNS["hold"]].where(df[COLUMNS["hold"]].ge(0))

    def ratio(flow, window):
        return flow.rolling(window).sum() / volume.rolling(window).sum().replace(0, np.nan)

    return pd.DataFrame({
        "stock_id": path.stem, "feature_date": df["date"],
        "inst_foreign_1": ratio(foreign, 1), "inst_foreign_5": ratio(foreign, 5),
        "inst_trust_1": ratio(trust, 1), "inst_trust_5": ratio(trust, 5),
        "inst_dealer_5": ratio(dealer, 5), "inst_total_20": ratio(total, 20),
        "hold_chg_1": hold.diff(1), "hold_chg_5": hold.diff(5),
        "_value": volume * close, "_foreign": foreign * close, "_trust": trust * close, "_total": total * close,
    })


def institutional_table(data_dir, stock_ids, history_dir=None):
    """Rows keyed by (stock_id, feature_date) for every stock in the universe."""
    frames = []
    for stock_id in stock_ids:
        history_path = Path(history_dir) / "market" / f"{stock_id}.csv" if history_dir is not None else None
        frames.append(stock_flow_features(Path(data_dir) / "market" / f"{stock_id}.csv", history_path))
    table = pd.concat(frames, ignore_index=True)
    day = table.groupby("feature_date")[["_value", "_foreign", "_trust", "_total"]].sum().sort_index()
    market = pd.DataFrame({
        "mkt_foreign_1": day["_foreign"] / day["_value"],
        "mkt_foreign_5": day["_foreign"].rolling(5).sum() / day["_value"].rolling(5).sum(),
        "mkt_trust_1": day["_trust"] / day["_value"],
        "mkt_total_5": day["_total"].rolling(5).sum() / day["_value"].rolling(5).sum(),
    }).reset_index()
    table = table.drop(columns=["_value", "_foreign", "_trust", "_total"]).merge(market, on="feature_date", how="left")
    return table.replace([np.inf, -np.inf], np.nan)


def add_inst_features(frame, data_dir, universe, history_dir=None):
    """Join flows onto build_dataset() rows; row order and count are preserved."""
    table = institutional_table(data_dir, universe, history_dir)
    keys = pd.DataFrame({"stock_id": frame["stock_id"].astype(str).to_numpy(),
                         "feature_date": frame["feature_date"].to_numpy()})
    joined = keys.merge(table, on=["stock_id", "feature_date"], how="left", validate="many_to_one")
    result = frame.copy()
    for column in INST_FEATURES:
        result[column] = joined[column].to_numpy()
    return result


def inst_coverage(frame):
    return frame[INST_FEATURES].notna().all(axis=1)
