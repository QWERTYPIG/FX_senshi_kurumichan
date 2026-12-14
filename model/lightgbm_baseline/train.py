"""Walk-forward regression validation, untouched final test, full-history deployment."""
import argparse
import importlib.metadata
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import (DATA_DIR, HISTORY_DIR, FEATURE_VERSION, MODEL_DIR, ROOT,
                      build_dataset, discover_stock_ids, read_template)
from validation import select_iterations, walk_forward_splits
from us_features import US_DATA_DIR, US_FEATURE_VERSION, add_us_features, model_features, us_coverage
from inst_features import INST_FEATURE_VERSION, add_inst_features, inst_coverage
from diagnostics import summarize_predictions
from calibration import THRESHOLDS, choose_threshold, calibration_history

BASE_PARAMS = dict(
    objective="regression", n_estimators=500, learning_rate=0.03,
    num_leaves=7, max_depth=4, min_child_samples=50,
    reg_lambda=1.0, random_state=42, n_jobs=4, verbosity=-1,
    deterministic=True, force_col_wise=True,
)
TUNABLE_PARAMS = {
    "n_estimators", "learning_rate", "num_leaves", "max_depth", "min_child_samples",
    "reg_alpha", "reg_lambda", "colsample_bytree", "subsample", "subsample_freq",
}


def validate_overrides(overrides):
    if not isinstance(overrides, dict) or overrides.keys() - TUNABLE_PARAMS:
        raise ValueError(f"Parameter overrides must be an object using only {sorted(TUNABLE_PARAMS)}")
    for name, value in overrides.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        if name in {"n_estimators", "num_leaves", "max_depth", "min_child_samples", "subsample_freq"}:
            if not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if name in {"n_estimators", "learning_rate", "min_child_samples"} and value <= 0:
            raise ValueError(f"{name} must be positive")
        if name == "num_leaves" and value < 2:
            raise ValueError("num_leaves must be at least 2")
        if name in {"reg_alpha", "reg_lambda", "subsample_freq"} and value < 0:
            raise ValueError(f"{name} must not be negative")
        if name in {"colsample_bytree", "subsample"} and not 0 < value <= 1:
            raise ValueError(f"{name} must be in (0, 1]")
    return overrides


def evaluate(frame, predicted_returns, threshold=0):
    actual_returns = frame["intraday_return"].to_numpy()

    prediction = (predicted_returns > threshold).astype(int)

    contribution = (
        (2 * prediction - 1) * actual_returns
    )
    diagnostics = summarize_predictions(frame, predicted_returns, threshold)

    return {
        "rows": len(frame),
        "dates": int(frame["date"].nunique()),
        "start": str(frame["date"].min().date()),
        "end": str(frame["date"].max().date()),
        "accuracy": float(
            np.mean(prediction == (actual_returns > 0))
        ),
        "score": float(contribution.mean()),
        "mse": float(
            np.mean((predicted_returns - actual_returns) ** 2)
        ),
        "mae": float(
            np.mean(np.abs(predicted_returns - actual_returns))
        ),
        "all_up_score": float(actual_returns.mean()),
        "all_down_score": float(-actual_returns.mean()),
        "prediction_days": diagnostics["prediction_days"],
        "uniform_direction_days": diagnostics["uniform_direction_days"],
        "up_predictions": diagnostics["up_predictions"],
        "down_predictions": diagnostics["down_predictions"],
    }


def prediction_rows(frame, predicted_returns, fold=None, threshold=0):
    result = pd.DataFrame({
        "date": frame["date"].to_numpy(), "id": frame["stock_id"].astype(str).to_numpy(),
        "actual_return": frame["intraday_return"].to_numpy(),
        "predicted_return": predicted_returns, "prediction": (predicted_returns > threshold).astype(int),
        "threshold": threshold,
    })
    if fold is not None:
        result.insert(0, "fold", fold)
    return result


def recency_weights(dates, half_life):
    if half_life is None:
        return None
    day_index, trading_dates = pd.factorize(dates, sort=True)
    age = len(trading_dates) - 1 - day_index
    weights = np.maximum(np.exp2(-age / half_life), np.finfo(np.float32).tiny)
    return weights / weights.mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--history-dir", type=Path, default=HISTORY_DIR)
    parser.add_argument("--stock-template", type=Path, default=ROOT / "model/all_down/all_down.csv")
    parser.add_argument("--artifacts-dir", type=Path, default=MODEL_DIR / "artifacts")
    parser.add_argument("--feature-set", choices=("baseline", "us", "us_inst"), default="baseline")
    parser.add_argument("--us-data-dir", type=Path, default=US_DATA_DIR)
    parser.add_argument("--match-us-coverage", action="store_true", help="Use identical US-covered rows for the baseline comparison")
    parameter_source = parser.add_mutually_exclusive_group()
    parameter_source.add_argument("--params", type=Path, help="JSON parameter overrides or exported best_params.json")
    parameter_source.add_argument("--baseline", action="store_true", help="Ignore saved tuning results and use original parameters")
    parser.add_argument("--validation-only", action="store_true", help="Save CV results without evaluating test or fitting deployment model")
    parser.add_argument("--train-end", help="Last allowed label date, YYYY-MM-DD (inclusive)")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--valid-days", type=int, default=20, help="Trading dates in each outer validation fold")
    parser.add_argument("--test-days", type=int, default=20, help="Untouched final test trading dates")
    parser.add_argument("--early-stop-days", type=int, default=20, help="Inner tuning dates before each outer fold")
    parser.add_argument("--min-train-days", type=int, default=252, help="Minimum inner training dates in the first fold")
    parser.add_argument("--threshold-calibration", choices=("chronological", "none"), default="chronological",
                        help="Choose thresholds using earlier out-of-fold predictions only (default)")
    parser.add_argument("--recency-half-life", type=int, metavar="TRADING_DAYS",
                        help="Halve training sample weight after this many trading days (default: equal weights)")
    args = parser.parse_args()
    if args.recency_half_life is not None and args.recency_half_life < 1:
        parser.error("--recency-half-life must be positive")
    weighting = {"method": "exponential_decay" if args.recency_half_life else "uniform",
                 "half_life_trading_days": args.recency_half_life}
    warmup_folds = 2 if args.threshold_calibration == "chronological" else 0
    features = model_features(args.feature_set)
    uses_us = args.feature_set in ("us", "us_inst")
    params_path = args.params
    saved = args.artifacts_dir / "best_params.json"
    if params_path is None and not args.baseline and saved.is_file():
        params_path = saved
    parameter_config = {}
    if params_path is not None:
        parameter_config = json.loads(params_path.read_text(encoding="utf-8"))
        if not isinstance(parameter_config, dict):
            parser.error("--params must contain a JSON object")
    overrides = validate_overrides(parameter_config.get("params", parameter_config))
    params = {**BASE_PARAMS, **overrides}
    prediction_stock_ids = read_template(args.stock_template)["id"].tolist()
    stock_ids = discover_stock_ids(args.data_dir, args.history_dir)
    if not set(prediction_stock_ids).issubset(stock_ids):
        raise ValueError("Some target stocks have no CSV in the historical or live data")
    frame = build_dataset(args.data_dir, stock_ids, history_dir=args.history_dir)
    frame = frame[frame["feature_date"].notna() & frame["intraday_return"].notna()].copy()
    if args.train_end:
        frame = frame[frame["date"] <= pd.Timestamp(args.train_end)]
    if uses_us or args.match_us_coverage:
        frame = add_us_features(frame, args.us_data_dir)
        frame = frame.loc[us_coverage(frame)].copy()
    if args.feature_set == "us_inst":
        frame = add_inst_features(frame, args.data_dir, stock_ids, args.history_dir)
        frame = frame.loc[inst_coverage(frame)].copy()
    dates = sorted(frame["date"].unique())
    try:
        splits, test_start = walk_forward_splits(
            dates, folds=args.cv_folds + warmup_folds, valid_days=args.valid_days, test_days=args.test_days,
            early_stop_days=args.early_stop_days, min_train_days=args.min_train_days,
        )
    except ValueError as error:
        parser.error(str(error))
    train = frame[frame["date"] < test_start]
    target = frame["stock_id"].isin(prediction_stock_ids)
    test = frame[(frame["date"] >= test_start) & target]
    if test.empty:
        raise ValueError("No target-stock labels in the test period")
    print(f"Training {len(stock_ids)} stocks, evaluating/predicting {len(prediction_stock_ids)} stocks. "
          f"Loaded {len(frame)} rows from {frame['date'].min().date()} "
          f"through {frame['date'].max().date()} (latest available valid labels).")
    folds, oof_frames, oof_returns, oof_thresholds = [], [], [], []
    calibration_rows, threshold_history = [], []
    for split in splits:
        inner_train = frame[frame["date"] <= split["inner_train_end"]]
        early_stop = frame[(frame["date"] >= split["early_stop_start"]) &
                           (frame["date"] <= split["train_end"]) & target]
        fold_train = frame[frame["date"] <= split["train_end"]]
        valid = frame[(frame["date"] >= split["valid_start"]) &
                      (frame["date"] <= split["valid_end"]) & target]
        if early_stop.empty or valid.empty:
            raise ValueError(f"Fold {split['fold']} has no target-stock tuning/validation labels")
        tuning = lgb.LGBMRegressor(**params)
        tuning.fit(
            inner_train[features], inner_train["intraday_return"],
            sample_weight=recency_weights(inner_train["date"], args.recency_half_life),
            eval_set=[(early_stop[features], early_stop["intraday_return"])],
            eval_metric="l2",
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        best = max(1, int(tuning.best_iteration_))
        # The outer fold is not used for early stopping. Refit on all earlier rows.
        fold_model = lgb.LGBMRegressor(**{**params, "n_estimators": best})
        fold_model.fit(fold_train[features], fold_train["intraday_return"],
                       sample_weight=recency_weights(fold_train["date"], args.recency_half_life))
        predicted = fold_model.predict(valid[features])
        fold_number = split["fold"] - warmup_folds
        if fold_number <= 0:
            calibration_rows.append(prediction_rows(valid, predicted, fold_number))
            print(f"Calibration warm-up {split['fold']}/{warmup_folds}: {split['valid_start'].date()}..{split['valid_end'].date()}")
            continue
        threshold = 0.0
        if warmup_folds:
            past = pd.concat(calibration_rows, ignore_index=True)
            record = calibration_history(past, valid["date"].min(), fold_number)
            threshold = record["threshold"]
            threshold_history.append(record)
        split = {**split, "fold": fold_number}
        calibration_rows.append(prediction_rows(valid, predicted, fold_number))
        result = {
            **{key: (str(value.date()) if isinstance(value, pd.Timestamp) else value)
               for key, value in split.items()},
            "train_rows": len(fold_train), "train_dates": int(fold_train["date"].nunique()),
            "train_start": str(fold_train["date"].min().date()), "best_iteration": best,
            "threshold": threshold,
            "validation_uncalibrated": evaluate(valid, predicted),
            "validation": evaluate(valid, predicted, threshold),
        }
        folds.append(result)
        oof_frames.append(valid)
        oof_returns.append(predicted)
        oof_thresholds.append(threshold)
        print(f"Fold {split['fold']}/{args.cv_folds}: "
              f"{result['valid_start']}..{result['valid_end']}, "
              f"iterations={best}, score={result['validation']['score']:.6f}")
    selected_iterations = select_iterations([fold["best_iteration"] for fold in folds])
    params["n_estimators"] = selected_iterations
    validation_frame = pd.concat(oof_frames, ignore_index=True)
    validation_returns = np.concatenate(oof_returns)
    final_threshold = choose_threshold(pd.concat(calibration_rows, ignore_index=True)) if warmup_folds else 0.0
    validation_thresholds = np.concatenate([np.full(len(f), t) for f, t in zip(oof_frames, oof_thresholds)])
    fold_summary = {
        metric: {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=0)),
                 "min": float(np.min(values)), "max": float(np.max(values))}
        for metric in ("accuracy", "score", "mse", "mae")
        for values in [[fold["validation"][metric] for fold in folds]]
    }
    metrics = {
        "training_stock_count": len(stock_ids), "evaluation_stock_count": len(prediction_stock_ids),
        "train_rows": len(train), "train_dates": int(train["date"].nunique()),
        "train_start": str(train["date"].min().date()),
        "train_end": str(train["date"].max().date()),
        "best_iteration": selected_iterations,
        "feature_set": args.feature_set, "feature_count": len(features),
        "training_weights": weighting,
        "cross_validation": {
            "method": "expanding_window", "folds": folds, "fold_summary": fold_summary,
            "valid_days": args.valid_days, "early_stop_days": args.early_stop_days,
            "min_train_days": args.min_train_days, "test_days": args.test_days,
            "iteration_selection": "median of inner early-stopping best iterations, rounded down",
            "positive_score_folds": sum(fold["validation"]["score"] > 0 for fold in folds),
        },
        "validation": evaluate(validation_frame, validation_returns, validation_thresholds),
        "validation_uncalibrated": evaluate(validation_frame, validation_returns),
        "threshold_calibration": {"method": args.threshold_calibration, "warmup_folds": warmup_folds,
                                  "candidates": list(THRESHOLDS) if warmup_folds else [],
                                  "history": threshold_history, "final_threshold": final_threshold},
        "search_params": {**BASE_PARAMS, **overrides},
        "parameter_source": str(params_path.resolve()) if params_path else "baseline",
    }
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([prediction_rows(f, p, fold["fold"], t)
               for f, p, fold, t in zip(oof_frames, oof_returns, folds, oof_thresholds)], ignore_index=True).to_csv(
                   args.artifacts_dir / "validation_predictions.csv", index=False)
    pd.DataFrame(threshold_history).to_csv(args.artifacts_dir / "threshold_history.csv", index=False)
    pd.concat(calibration_rows, ignore_index=True).to_csv(args.artifacts_dir / "calibration_predictions.csv", index=False)
    pd.json_normalize(folds).to_csv(args.artifacts_dir / "fold_metrics.csv", index=False)
    if args.validation_only:
        (args.artifacts_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
        return
    # Only evaluate test after the parameters have been fixed.
    model = lgb.LGBMRegressor(**params)
    model.fit(train[features], train["intraday_return"],
              sample_weight=recency_weights(train["date"], args.recency_half_life))
    metrics["test"] = evaluate(test, model.predict(test[features]), final_threshold)
    metrics["test_uncalibrated"] = evaluate(test, model.predict(test[features]))
    # Freeze iteration count, then refit on ALL allowed dates for future inference.
    # The saved model's full-history outputs must not be used to report test scores.
    final = lgb.LGBMRegressor(**params)
    final.fit(frame[features], frame["intraday_return"],
              sample_weight=recency_weights(frame["date"], args.recency_half_life))
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    final.booster_.save_model(str(args.artifacts_dir / "model.txt"))
    metadata = {
        "feature_version": FEATURE_VERSION, "features": features, "stock_ids": stock_ids,
        "feature_set": args.feature_set, "us_feature_version": US_FEATURE_VERSION if uses_us else None,
        "inst_feature_version": INST_FEATURE_VERSION if args.feature_set == "us_inst" else None,
        "prediction_stock_ids": prediction_stock_ids,
        "training_rows": len(frame), "training_dates": len(dates),
        "training_start": str(frame["date"].min().date()),
        "trained_through": str(frame["date"].max().date()),
        "data_sources": {"history_dir": str(args.history_dir.resolve()),
                         "data_dir": str(args.data_dir.resolve()),
                         "overlap_policy": "live row replaces historical row"},
        "threshold": final_threshold, "params": params,
        "training_weights": weighting,
        "threshold_calibration": metrics["threshold_calibration"],
        "us_data_dir": str(args.us_data_dir.resolve()) if uses_us else None,
        "us_availability_assumption": "08:10 Asia/Taipei after NY session close; forecast 08:25" if uses_us else None,
        "validation_method": "expanding_window", "cv_folds": args.cv_folds,
        "parameter_source": metrics["parameter_source"],
        "parameter_selection": parameter_config.get("selection"),
        "versions": {name: importlib.metadata.version(name)
                     for name in ("numpy", "pandas", "lightgbm", "scikit-learn")},
    }
    for filename, content in [("metadata.json", metadata), ("metrics.json", metrics)]:
        (args.artifacts_dir / filename).write_text(
            json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    pd.DataFrame({"feature": features, "gain": final.booster_.feature_importance("gain")}).sort_values(
        "gain", ascending=False).to_csv(args.artifacts_dir / "feature_importance.csv", index=False)
    prediction_rows(test, model.predict(test[features]), threshold=final_threshold).to_csv(args.artifacts_dir / "test_predictions.csv", index=False)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Saved deployment model trained through {metadata['trained_through']} to {args.artifacts_dir}")


if __name__ == "__main__":
    main()
