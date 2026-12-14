"""Write manager-compatible predictions with time and data freshness checks."""
import argparse
import json
import os
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from features import DATA_DIR, HISTORY_DIR, FEATURE_VERSION, MODEL_DIR, TEMPLATE, build_dataset, read_template
from us_features import US_DATA_DIR, US_FEATURE_VERSION, add_us_features, model_features, us_coverage
from inst_features import INST_FEATURE_VERSION, add_inst_features, inst_coverage
from diagnostics import prediction_warnings, summarize_predictions


def prediction_template(template_path, date, stock_ids):
    if date:
        parsed = pd.to_datetime(date, format="%Y-%m-%d", errors="raise")
        if parsed.strftime("%Y-%m-%d") != date:
            raise ValueError("--date must use YYYY-MM-DD format")
        return pd.DataFrame({"id": stock_ids, date: 0})
    if not template_path.is_file():
        raise ValueError(
            f"No prediction template at {template_path}. "
            "Specify --date YYYY-MM-DD or --template path/to/daily_sample_submission.csv."
        )
    return read_template(template_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--history-dir", type=Path, default=HISTORY_DIR)
    parser.add_argument("--us-data-dir", type=Path, default=US_DATA_DIR)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--template", type=Path, default=TEMPLATE,
                           help="Default: MANAGER_TEMPLATE or manager_data/template.csv")
    selection.add_argument("--date", help="Predict one explicit date (YYYY-MM-DD) for the target stock list")
    parser.add_argument("--output", type=Path, default=Path(os.environ.get("MANAGER_OUTPUT", "prediction.csv")))
    parser.add_argument("--artifacts-dir", type=Path, default=MODEL_DIR / "artifacts")
    parser.add_argument("--max-history-age-days", type=int, default=10,
                        help="Maximum calendar days between source and target dates")
    args = parser.parse_args()
    metadata_path = args.artifacts_dir / "metadata.json"
    if not metadata_path.exists():
        raise ValueError("No trained model. Run train.py or manager's retrain action first.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    feature_set = metadata.get("feature_set", "baseline")
    if feature_set not in ("baseline", "us", "us_inst"):
        raise ValueError("Unknown feature set; retrain the model")
    features = metadata["features"]
    if (features not in (model_features(feature_set), model_features(feature_set, include_stock_id=True))
            or metadata["feature_version"] != FEATURE_VERSION):
        raise ValueError("Feature implementation changed; retrain the model")
    if feature_set in ("us", "us_inst") and metadata.get("us_feature_version") != US_FEATURE_VERSION:
        raise ValueError("US feature implementation changed; retrain the model")
    if feature_set == "us_inst" and metadata.get("inst_feature_version") != INST_FEATURE_VERSION:
        raise ValueError("Institutional feature implementation changed; retrain the model")
    try:
        template = prediction_template(args.template, args.date, metadata["prediction_stock_ids"])
    except ValueError as error:
        parser.error(str(error))
    stock_ids = template["id"].tolist()
    if stock_ids != metadata["prediction_stock_ids"]:
        raise ValueError("Template stock list/order differs from the saved target list; retrain the model")
    dates = list(template.columns[1:])
    if min(pd.to_datetime(dates)) <= pd.Timestamp(metadata["trained_through"]):
        parser.error(
            f"Template dates {min(dates)} through {max(dates)} must be after "
            f"trained_through={metadata['trained_through']}. "
            "Use --date YYYY-MM-DD for a later prediction date or --template with a daily sample. "
            "For historical evaluation use artifacts/metrics.json and test_predictions.csv."
        )
    frame = build_dataset(args.data_dir, stock_ids, dates=dates, history_dir=args.history_dir,
                          category_ids=metadata["stock_ids"])
    age = (frame["date"] - frame["feature_date"]).dt.days
    if frame["feature_date"].isna().any() or (age > args.max_history_age_days).any():
        raise ValueError("Missing or stale price history; synchronize data before predicting")
    if feature_set in ("us", "us_inst"):
        frame = add_us_features(frame, args.us_data_dir, forecast_mode=metadata.get("forecast_mode", "normal"))
        if not us_coverage(frame).all():
            raise ValueError("US history is missing, stale or lacks rolling warm-up; run script/update_us.py")
    if feature_set == "us_inst":
        # Market-wide flows need the whole training universe, not only the target stocks.
        frame = add_inst_features(frame, args.data_dir, metadata["stock_ids"], args.history_dir)
        if not inst_coverage(frame).all():
            raise ValueError("Institutional flow data is missing for the latest source date; synchronize data")
    model = lgb.Booster(model_file=str(args.artifacts_dir / "model.txt"))
    if model.feature_name() != features:
        raise ValueError("Model and metadata feature lists differ; restore matching artifacts or retrain")
    frame["predicted_return"] = model.predict(frame[features])
    summary = summarize_predictions(frame, frame["predicted_return"].to_numpy(), metadata["threshold"])
    frame["prediction"] = (frame["predicted_return"] > metadata["threshold"]).astype(int)
    summary.update(model_directory=str(args.artifacts_dir.resolve()), feature_set=feature_set,
                   trained_through=metadata["trained_through"], trees=model.num_trees(), threshold=metadata["threshold"],
                   prediction_kind=metadata.get("prediction_kind", "return"), forecast_mode=metadata.get("forecast_mode", "normal"))
    print(f"Model: {summary['model_directory']}, trained through {summary['trained_through']}, "
          f"features={feature_set}, trees={summary['trees']}, threshold={summary['threshold']:.6f}")
    for day in summary["days"]:
        day["warnings"] = prediction_warnings(day)
        print(f"{day['date']}: up={day['up']}, down={day['down']}, "
              f"{summary['prediction_kind']}=[{day['raw_min']:.6%}, {day['raw_max']:.6%}], "
              f"distinct_raw={day['distinct_raw_predictions']}, "
              f"TW source={day.get('taiwan_source_start')}..{day.get('taiwan_source_end')}, "
              f"US age={day.get('us_max_age_days', 'N/A')} days")
        for warning in day["warnings"]:
            print(f"注意：{warning}")
    lookup = frame.pivot(index="stock_id", columns="date", values="prediction")
    for date in dates:
        template[date] = lookup.loc[stock_ids, pd.Timestamp(date)].to_numpy()
    # Do not touch an existing prediction until all checks and inference succeed.
    temp = args.output.with_suffix(".csv.tmp")
    template.to_csv(temp, index=False)
    columns = ["date", "stock_id", "feature_date", "predicted_return", "prediction"]
    if "us_age_days" in frame:
        columns.append("us_age_days")
    details_path = args.output.with_name(args.output.stem + "_details.csv")
    details_temp = details_path.with_suffix(".csv.tmp")
    renames = {"stock_id": "id"}
    if summary["prediction_kind"] == "probability":
        renames["predicted_return"] = "probability"
    frame[columns].rename(columns=renames).to_csv(details_temp, index=False)
    details_temp.replace(details_path)
    summary_path = args.output.with_name(args.output.stem + "_diagnostics.json")
    summary_temp = summary_path.with_suffix(".json.tmp")
    summary_temp.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    summary_temp.replace(summary_path)
    temp.replace(args.output)
    print(f"Wrote {args.output}: {len(stock_ids)} stocks, {len(dates)} dates")


if __name__ == "__main__":
    main()
