"""Expose raw regression output without changing its binary decision rule."""
import numpy as np
import pandas as pd


def summarize_predictions(frame, predicted_returns, threshold=0):
    values = np.asarray(predicted_returns, dtype=float)
    if values.ndim != 1 or len(values) != len(frame) or not len(values):
        raise ValueError("Expected one predicted return for each nonempty input row")
    if not np.isfinite(values).all() or not np.isfinite(threshold).all():
        raise ValueError("Predicted returns and threshold must be finite")
    work = frame[["date"]].copy()
    work["predicted_return"] = values
    work["prediction"] = (values > threshold).astype(int)
    for name in ("feature_date", "us_age_days"):
        if name in frame:
            work[name] = frame[name].to_numpy()
    days = []
    for date, group in work.groupby("date", sort=True):
        up = int(group["prediction"].sum())
        result = {
            "date": str(pd.Timestamp(date).date()), "stocks": len(group),
            "up": up, "down": len(group) - up, "all_same_direction": up in (0, len(group)),
            "raw_min": float(group["predicted_return"].min()),
            "raw_max": float(group["predicted_return"].max()),
            "raw_mean": float(group["predicted_return"].mean()),
            "raw_std": float(group["predicted_return"].std(ddof=0)),
            "distinct_raw_predictions": int(group["predicted_return"].nunique()),
        }
        if "feature_date" in group and group["feature_date"].notna().all():
            result.update(
                taiwan_source_start=str(pd.Timestamp(group["feature_date"].min()).date()),
                taiwan_source_end=str(pd.Timestamp(group["feature_date"].max()).date()),
                taiwan_max_age_days=int((pd.Timestamp(date) - group["feature_date"]).dt.days.max()),
            )
        if "us_age_days" in group:
            result["us_max_age_days"] = int(group["us_age_days"].max())
        days.append(result)
    return {
        "prediction_days": len(days), "uniform_direction_days": sum(day["all_same_direction"] for day in days),
        "up_predictions": int(work["prediction"].sum()),
        "down_predictions": int(len(work) - work["prediction"].sum()), "days": days,
    }


def prediction_warnings(day):
    messages = []
    if day["all_same_direction"]:
        messages.append("全部股票同方向；請查看原始報酬範圍，這不一定是輸出錯誤")
    if day.get("taiwan_max_age_days", 0) > 3:
        messages.append(f"台股來源距預測日最多 {day['taiwan_max_age_days']} 個日曆日，請確認休市或同步狀態")
    if day.get("us_max_age_days", 0) > 3:
        messages.append(f"美股來源距預測日最多 {day['us_max_age_days']} 個日曆日，請確認休市或同步狀態")
    return messages
