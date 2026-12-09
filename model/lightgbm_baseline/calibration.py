"""Select a return threshold from strictly earlier out-of-fold labels."""
import numpy as np
import pandas as pd

THRESHOLDS = (-0.002, -0.001, -0.0005, -0.00025, 0.0, 0.00025, 0.0005)


def choose_threshold(past):
    if past.empty:
        raise ValueError("Threshold calibration requires earlier OOF predictions")
    values = past[["predicted_return", "actual_return"]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Calibration returns must be finite")
    scores = []
    for threshold in THRESHOLDS:
        contribution = pd.Series(
            (2 * (values[:, 0] > threshold) - 1) * values[:, 1], index=past.index)
        score = contribution.groupby(past["fold"]).mean().mean()
        scores.append((float(score), threshold))
    return min(scores, key=lambda item: (-item[0], abs(item[1]), item[1]))[1]


def calibration_history(past, valid_start, fold):
    end = pd.Timestamp(past["date"].max())
    if end >= pd.Timestamp(valid_start):
        raise ValueError("Calibration must use strictly earlier OOF labels")
    return {"fold": fold, "threshold": choose_threshold(past),
            "calibration_end": str(end.date()),
            "calibration_dates": int(past["date"].nunique())}
