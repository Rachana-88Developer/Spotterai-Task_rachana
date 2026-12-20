from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

from baseline import (
    EXPECTED_SPLIT_COUNTS,
    chronological_split,
    evaluate_median_baselines,
    historical_median_predictions,
    regression_metrics,
)
from features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, FreightPreprocessor


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "phase3_results"
MODELS_DIR = ROOT / "phase3_models"
SEED = 42
EARLY_STOPPING_ROUNDS = 100


def assert_feature_integrity(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    training_features: pd.DataFrame,
    validation_features: pd.DataFrame,
) -> None:
    forbidden = {"load_id", "posted_rate", "market_index", "quote_signal"}
    if forbidden.intersection(training_features.columns):
        raise ValueError("A prohibited identifier, target, or unverified feature entered the model matrix.")
    if list(training_features.columns) != list(FEATURE_COLUMNS):
        raise ValueError("Training feature columns do not match the approved feature schema.")
    if list(validation_features.columns) != list(training_features.columns):
        raise ValueError("Training and September feature schemas differ.")
    if not training_features.index.equals(training.index):
        raise ValueError("Training feature rows are not aligned to their source records.")
    if not validation_features.index.equals(validation.index):
        raise ValueError("September feature rows are not aligned to their source records.")
    for features in (training_features, validation_features):
        numeric = features.select_dtypes(include="number").to_numpy(dtype=float)
        if not np.isfinite(numeric).all():
            raise ValueError("Model features contain NaN or infinite numeric values.")
        for column in CATEGORICAL_FEATURES:
            if not isinstance(features[column].dtype, pd.CategoricalDtype):
                raise ValueError(f"Categorical feature {column} is not encoded consistently.")


def assert_predictions(predictions: np.ndarray, expected_rows: int, model_name: str) -> None:
    if predictions.ndim != 1 or len(predictions) != expected_rows:
        raise ValueError(f"{model_name} predictions do not match the September row count.")
    if not np.isfinite(predictions).all():
        raise ValueError(f"{model_name} predictions contain NaN or infinite values.")


def fit_lightgbm(
    training_features: pd.DataFrame,
    training_target: pd.Series,
    validation_features: pd.DataFrame,
    validation_target: pd.Series,
) -> tuple[LGBMRegressor, np.ndarray, float]:
    model = LGBMRegressor(
        objective="regression",
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        n_estimators=1500,
        min_child_samples=30,
        random_state=SEED,
        n_jobs=-1,
        verbosity=-1,
    )
    start = time.perf_counter()
    model.fit(
        training_features,
        training_target,
        eval_X=validation_features,
        eval_y=validation_target,
        eval_metric="l1",
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    training_seconds = time.perf_counter() - start
    predictions = model.predict(validation_features, num_iteration=model.best_iteration_)
    return model, predictions, training_seconds


def fit_xgboost(
    training_features: pd.DataFrame,
    training_target: pd.Series,
    validation_features: pd.DataFrame,
    validation_target: pd.Series,
) -> tuple[XGBRegressor, np.ndarray, float]:
    model = XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        learning_rate=0.05,
        max_depth=6,
        n_estimators=1500,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=SEED,
        n_jobs=-1,
        eval_metric="mae",
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        enable_categorical=True,
    )
    start = time.perf_counter()
    model.fit(
        training_features,
        training_target,
        eval_set=[(validation_features, validation_target)],
        verbose=False,
    )
    training_seconds = time.perf_counter() - start
    predictions = model.predict(validation_features, iteration_range=(0, model.best_iteration + 1))
    return model, predictions, training_seconds


def feature_importance_rows(model_name: str, model: object) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if model_name == "lightgbm":
        estimator = model
        for importance_type in ("gain", "split"):
            values = estimator.booster_.feature_importance(importance_type=importance_type)
            rows.extend(
                {
                    "model": model_name,
                    "feature": feature,
                    "importance_type": importance_type,
                    "importance": float(value),
                }
                for feature, value in zip(FEATURE_COLUMNS, values)
            )
    else:
        booster = model.get_booster()
        gain = booster.get_score(importance_type="gain")
        rows.extend(
            {
                "model": model_name,
                "feature": feature,
                "importance_type": "gain",
                "importance": float(gain.get(feature, 0.0)),
            }
            for feature in FEATURE_COLUMNS
        )
    return rows


def error_slice_rows(
    validation: pd.DataFrame,
    lane_seen: pd.Series,
    predictions: dict[str, pd.Series],
) -> pd.DataFrame:
    distance_group = pd.cut(
        validation["distance"],
        bins=[0, 500, 1000, 1500, 2000, np.inf],
        labels=["<500", "500-999", "1000-1499", "1500-1999", "2000+"],
        right=False,
    ).astype("string")
    segments = {
        "lane_familiarity": lane_seen.map({True: "seen", False: "unseen"}),
        "equipment": validation["equipment"].astype("string"),
        "distance": distance_group,
    }
    rows = []
    for model_name, predicted in predictions.items():
        for segment_type, labels in segments.items():
            for segment in labels.dropna().unique():
                mask = labels.eq(segment)
                metrics = regression_metrics(validation.loc[mask, "posted_rate"], predicted.loc[mask])
                rows.append(
                    {
                        "model": model_name,
                        "segment_type": segment_type,
                        "segment": str(segment),
                        "rows": int(mask.sum()),
                        "mae": metrics["mae"],
                        "rmse": metrics["rmse"],
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    data = pd.read_csv(ROOT / "train-test.csv", parse_dates=["date"])
    training, development_validation, final_holdout = chronological_split(data)
    split_counts = {
        "training_jan_aug": len(training),
        "development_validation_september": len(development_validation),
        "untouched_holdout_october": len(final_holdout),
    }
    expected_counts = {
        "training_jan_aug": EXPECTED_SPLIT_COUNTS["training"],
        "development_validation_september": EXPECTED_SPLIT_COUNTS["development_validation"],
        "untouched_holdout_october": EXPECTED_SPLIT_COUNTS["final_holdout"],
    }
    if split_counts != expected_counts:
        raise ValueError(f"Unexpected chronological split: {split_counts}")

    preprocessor = FreightPreprocessor()
    training_features = preprocessor.fit_transform(training)
    validation_features = preprocessor.transform(development_validation)
    assert_feature_integrity(training, development_validation, training_features, validation_features)
    training_target = training["posted_rate"].astype(float)
    validation_target = development_validation["posted_rate"].astype(float)

    baseline_start = time.perf_counter()
    baseline_metrics = evaluate_median_baselines(training, development_validation)
    baseline_seconds = time.perf_counter() - baseline_start
    median_predictions, lane_fallback_rows = historical_median_predictions(training, development_validation)
    predictions_by_model: dict[str, pd.Series] = {
        "historical_lane_median": median_predictions["lane_median_with_fallback"]
    }

    print("Fitting LightGBM with September-only MAE early stopping...")
    lightgbm_model, lightgbm_predictions, lightgbm_seconds = fit_lightgbm(
        training_features, training_target, validation_features, validation_target
    )
    assert_predictions(lightgbm_predictions, len(development_validation), "LightGBM")
    predictions_by_model["lightgbm"] = pd.Series(lightgbm_predictions, index=development_validation.index)

    print("Fitting XGBoost with September-only MAE early stopping...")
    xgboost_model, xgboost_predictions, xgboost_seconds = fit_xgboost(
        training_features, training_target, validation_features, validation_target
    )
    assert_predictions(xgboost_predictions, len(development_validation), "XGBoost")
    predictions_by_model["xgboost"] = pd.Series(xgboost_predictions, index=development_validation.index)

    baseline_row = baseline_metrics.loc[
        baseline_metrics["model"].eq("lane_median_with_fallback")
    ].iloc[0]
    training_times = {
        "historical_lane_median": baseline_seconds,
        "lightgbm": lightgbm_seconds,
        "xgboost": xgboost_seconds,
    }
    best_iterations = {
        "historical_lane_median": 0,
        "lightgbm": int(lightgbm_model.best_iteration_),
        "xgboost": int(xgboost_model.best_iteration) + 1,
    }
    metric_rows = []
    for model_name, predicted in predictions_by_model.items():
        metrics = regression_metrics(validation_target, predicted)
        improvement = float(baseline_row["mae"] - metrics["mae"])
        metric_rows.append(
            {
                "model": model_name,
                "rows": len(development_validation),
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "r2": metrics["r2"],
                "training_seconds": training_times[model_name],
                "best_iteration": best_iterations[model_name],
                "mae_improvement_vs_lane_baseline": improvement,
                "mae_improvement_pct_vs_lane_baseline": 100 * improvement / float(baseline_row["mae"]),
                "lane_fallback_rows": lane_fallback_rows if model_name == "historical_lane_median" else 0,
            }
        )
    comparison = pd.DataFrame(metric_rows)

    lane_history = pd.DataFrame(
        {
            "pickup": training["pickup"].astype(str),
            "delivery": training["delivery"].astype(str),
        }
    )
    training_lanes = set(zip(lane_history["pickup"], lane_history["delivery"]))
    validation_lanes = list(zip(development_validation["pickup"].astype(str), development_validation["delivery"].astype(str)))
    lane_seen = pd.Series([lane in training_lanes for lane in validation_lanes], index=development_validation.index)
    diagnostics = error_slice_rows(development_validation, lane_seen, predictions_by_model)

    prediction_output = development_validation[["load_id", "date", "pickup", "delivery", "equipment", "distance"]].copy()
    prediction_output["lane_seen_in_jan_aug"] = lane_seen
    prediction_output["actual_rate"] = validation_target
    prediction_output["historical_lane_median_prediction"] = predictions_by_model["historical_lane_median"]
    for model_name in ("lightgbm", "xgboost"):
        prediction_output[f"{model_name}_prediction"] = predictions_by_model[model_name]
        prediction_output[f"{model_name}_absolute_error"] = (
            validation_target - predictions_by_model[model_name]
        ).abs()

    largest_errors = []
    for model_name in predictions_by_model:
        errors = (validation_target - predictions_by_model[model_name]).abs()
        top_indices = errors.nlargest(20).index
        for row_index in top_indices:
            largest_errors.append(
                {
                    "model": model_name,
                    "load_id": development_validation.loc[row_index, "load_id"],
                    "lane": f"{development_validation.loc[row_index, 'pickup']} -> {development_validation.loc[row_index, 'delivery']}",
                    "equipment": development_validation.loc[row_index, "equipment"],
                    "distance": development_validation.loc[row_index, "distance"],
                    "actual_rate": validation_target.loc[row_index],
                    "predicted_rate": predictions_by_model[model_name].loc[row_index],
                    "absolute_error": errors.loc[row_index],
                }
            )

    importance = pd.DataFrame(
        feature_importance_rows("lightgbm", lightgbm_model)
        + feature_importance_rows("xgboost", xgboost_model)
    ).sort_values(["model", "importance_type", "importance"], ascending=[True, True, False])

    RESULTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    comparison.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    prediction_output.to_csv(RESULTS_DIR / "september_predictions.csv", index=False)
    importance.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)
    diagnostics.to_csv(RESULTS_DIR / "september_error_slices.csv", index=False)
    pd.DataFrame(largest_errors).to_csv(RESULTS_DIR / "september_largest_errors.csv", index=False)
    lightgbm_model.booster_.save_model(str(MODELS_DIR / "lightgbm_september.txt"))
    xgboost_model.save_model(str(MODELS_DIR / "xgboost_september.json"))

    config = {
        "training_months": "January-August 2025",
        "early_stopping_month": "September 2025",
        "untouched_holdout_month": "October 2025",
        "split_counts": split_counts,
        "features": list(FEATURE_COLUMNS),
        "excluded_features": ["load_id", "posted_rate", "market_index", "quote_signal"],
        "preprocessing_numeric_medians": preprocessor.numeric_medians_,
        "preprocessing_categories": {key: list(value) for key, value in preprocessor.categories_.items()},
        "preprocessing_fallback_categories": preprocessor.fallback_categories_,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "random_state": SEED,
        "lightgbm": lightgbm_model.get_params(),
        "xgboost": xgboost_model.get_params(),
        "library_versions": {"lightgbm": lgb.__version__, "xgboost": xgb.__version__},
    }
    (RESULTS_DIR / "training_config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")

    print("\nChronological split counts:", split_counts)
    print("October labels were excluded from fitting, early stopping, and model comparison.")
    print("No final validation.csv rows were loaded or used.")
    print("\nModel comparison:")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nLane MAE:")
    print(
        diagnostics.loc[diagnostics["segment_type"].eq("lane_familiarity"),
                        ["model", "segment", "rows", "mae", "rmse"]].to_string(index=False)
    )
    print("\nTop feature importances:")
    print(
        importance.loc[importance["importance_type"].eq("gain")]
        .groupby("model", group_keys=False)
        .head(8)
        .to_string(index=False)
    )
    print(f"\nSaved comparison, diagnostics, predictions, config to {RESULTS_DIR.name}/")
    print(f"Saved fitted models to {MODELS_DIR.name}/")


if __name__ == "__main__":
    main()