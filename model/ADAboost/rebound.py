"""Detect large S&P 500 drops using the contest's pre-open global feed."""

from pathlib import Path

import numpy as np
import pandas as pd


REBOUND_THRESHOLD = -0.025


def preopen_market_return(frame: pd.DataFrame, history_dir: Path, data_dir: Path) -> pd.Series:
    """Compare today's published US level with the level at the previous Taiwan session."""
    rows = []
    for directory in (history_dir, data_dir):
        path = directory / "global" / "global_data.csv"
        if path.is_file():
            rows.append(pd.read_csv(path, usecols=["date", "^GSPC"], parse_dates=["date"]))
    if not rows:
        return pd.Series(np.nan, index=frame.index, dtype=float)

    global_rows = pd.concat(rows, ignore_index=True).drop_duplicates("date", keep="last")
    levels = pd.to_numeric(global_rows.set_index("date")["^GSPC"], errors="coerce").sort_index()
    levels = levels.where(np.isfinite(levels) & levels.gt(0)).dropna()
    if levels.empty:
        return pd.Series(np.nan, index=frame.index, dtype=float)

    previous_session = frame.groupby("date")["feature_date"].transform("max")
    previous_level = levels.reindex(pd.DatetimeIndex(previous_session), method="ffill").to_numpy()
    current_level = frame["date"].map(levels)
    return current_level / previous_level - 1


def rebound_predictions(market_return: pd.Series) -> np.ndarray:
    return market_return.lt(REBOUND_THRESHOLD).to_numpy(dtype=int)
