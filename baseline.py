from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

from features import FreightPreprocessor, build_features


ROOT = Path(__file__).resolve().parent
EXPECTED_SPLIT_COUNTS = {"training": 38_477, "development_validation": 4_670, "final_holdout": 4_853}


def chronological_split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dates = pd.to_datetime(data["date"], errors="coerce")
    training = data.loc[dates.dt.month.le(8)].copy()
    development_validation = data.loc[dates.dt.month.eq(9)].copy()
    final_holdout = data.loc[dates.dt.month.eq(10)].copy()
    return training, development_validation, final_holdout


def regression_metrics(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    actual_values = actual.to_numpy(dtype=float)
    predicted_values = predicted.to_numpy(dtype=float)
    errors = actual_values - predicted_values
    total_variance = float(np.square(actual_values - actual_values.mean()).sum())
    r_squared = 1.0 - float(np.square(errors).sum()) / total_variance if total_variance else float("nan")
    return {
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt(np.square(errors).mean())),
        "r2": r_squared,
    }


def evaluate_median_baselines(
    history: pd.DataFrame,
    validation: pd.DataFrame,
    min_lane_observations: int = 3,
) -> pd.DataFrame:
    predictions, lane_fallback_rows = historical_median_predictions(
        history, validation, min_lane_observations
    )
    rows = []
    for name, predicted in predictions.items():
        metrics = regression_metrics(validation["posted_rate"], predicted)
        rows.append(
            {
                "model": name,
                "rows": len(validation),
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "r2": metrics["r2"],
                "lane_fallback_rows": lane_fallback_rows if name == "lane_median_with_fallback" else 0,
                "minimum_lane_observations": min_lane_observations if name == "lane_median_with_fallback" else 0,
            }
        )
    return pd.DataFrame(rows)


def historical_median_predictions(
    history: pd.DataFrame,
    validation: pd.DataFrame,
    min_lane_observations: int = 3,
) -> tuple[dict[str, pd.Series], int]:
    history_features = build_features(history)
    validation_features = build_features(validation)
    global_median = float(history["posted_rate"].median())

    equipment_medians = pd.DataFrame(
        {"equipment": history_features["equipment"], "rate": history["posted_rate"].to_numpy()}
    ).groupby("equipment")["rate"].median()
    equipment_prediction = validation_features["equipment"].map(equipment_medians).fillna(global_median)

    lane_history = pd.DataFrame(
        {"lane": history_features["lane"], "rate": history["posted_rate"].to_numpy()}
    ).groupby("lane")["rate"].agg(["median", "size"])
    lane_medians = lane_history.loc[
        lane_history["size"].ge(min_lane_observations), "median"
    ]
    lane_prediction = validation_features["lane"].map(lane_medians)
    lane_fallback_rows = int(lane_prediction.isna().sum())
    lane_prediction = lane_prediction.fillna(equipment_prediction)

    predictions = {
        "global_median": pd.Series(global_median, index=validation.index),
        "equipment_median": equipment_prediction,
        "lane_median_with_fallback": lane_prediction,
    }
    return predictions, lane_fallback_rows


def print_quality_summary(data: pd.DataFrame) -> None:
    weight = pd.to_numeric(data["weight"], errors="coerce")
    invalid_weight = weight.notna() & weight.le(0)
    overlap = int((weight.isna() & invalid_weight).sum())
    print("Data-quality findings (all labeled months, descriptive only):")
    print(
        f"  weight missing={int(weight.isna().sum())}, zero={int(weight.eq(0).sum())}, "
        f"negative={int(weight.lt(0).sum())}, missing/non-positive overlap={overlap}"
    )
    invalid_by_equipment = data.assign(invalid_weight=weight.lt(0)).groupby("equipment")["invalid_weight"].agg(
        ["sum", "mean"]
    )
    print("  negative weights by equipment (count, share):")
    print(invalid_by_equipment.to_string())
    negative_by_day = data.loc[invalid_weight].groupby(pd.to_datetime(data.loc[invalid_weight, "date"]))
    daily_counts = negative_by_day.size()
    print(f"  negative weights span {len(daily_counts)} days; maximum on one day={int(daily_counts.max())}")

    monthly = data.assign(
        month=pd.to_datetime(data["date"]).dt.to_period("M"),
        missing_weight=weight.isna(),
        negative_weight=weight.lt(0),
        missing_market=data["market_index"].isna(),
        missing_quote=data["quote_signal"].isna(),
    )
    summary = monthly.groupby("month").agg(
        rows=("date", "size"),
        missing_weight=("missing_weight", "sum"),
        negative_weight=("negative_weight", "sum"),
        missing_market=("missing_market", "sum"),
        missing_quote=("missing_quote", "sum"),
    )
    print("  monthly missing/invalid counts:")
    print(summary.to_string())


def main() -> None:
    data = pd.read_csv(ROOT / "train-test.csv", parse_dates=["date"])
    print_quality_summary(data)

    training, development_validation, final_holdout = chronological_split(data)
    actual_counts = {
        "training": len(training),
        "development_validation": len(development_validation),
        "final_holdout": len(final_holdout),
    }
    print("\nChronological split:", actual_counts)
    if actual_counts != EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"Unexpected chronological split counts: {actual_counts}")

    preprocessor = FreightPreprocessor()
    training_features = preprocessor.fit_transform(training)
    validation_features = preprocessor.transform(development_validation)
    if list(training_features.columns) != list(validation_features.columns):
        raise RuntimeError("Training and validation feature schemas differ.")
    print("\nModel features:", list(training_features.columns))
    print("market_index and quote_signal are excluded pending source/timing confirmation.")

    results = evaluate_median_baselines(training, development_validation)
    print("\nSeptember baseline metrics:")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nOctober was counted for split verification only; its labels were not evaluated.")
    print("Baseline metrics are also recorded in phase3_results/model_comparison.csv")


if __name__ == "__main__":
    main()