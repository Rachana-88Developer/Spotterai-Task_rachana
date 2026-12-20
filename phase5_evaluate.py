from __future__ import annotations

import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from baseline import historical_median_predictions, regression_metrics
from features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, FreightPreprocessor, build_features


ROOT = Path(__file__).resolve().parent
FROZEN_CONFIG = ROOT / "phase5_frozen_config.json"
DEVELOPMENT_ROWS = 43_147
HOLDOUT_ROWS = 4_853


def load_frozen_config() -> dict:
    with FROZEN_CONFIG.open(encoding="utf-8") as file:
        return json.load(file)


def verify_frozen_artifacts(config: dict) -> None:
    for candidate in ("original_lightgbm", "xgboost", "pso_lightgbm"):
        record = config["candidates"][candidate]
        path = ROOT / record["artifact"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != record["artifact_sha256"]:
            raise RuntimeError(f"Frozen artifact changed after configuration freeze: {record['artifact']}")
    frozen_sources = {
        "phase3_results/training_config.json": "ada48c4d500965e30c4d95edf21c2af3d19e59a6b2fc17ffbcb89411a779250b",
        "phase4_results/pso_experiment_config.json": "5c0f990ce4da7262d9e33fb5d7576553b05504912a7e614db3e60200be860b7d",
        "phase4_results/pso_best_parameters.json": "84a58ae06270511f4a381d493c25a6c2d5f720ce74705a9a606a2fd8781167a2",
    }
    for relative_path, expected_digest in frozen_sources.items():
        digest = hashlib.sha256((ROOT / relative_path).read_bytes()).hexdigest()
        if digest != expected_digest:
            raise RuntimeError(f"Frozen configuration changed: {relative_path}")
    matrix_digest = hashlib.sha256((ROOT / "phase5_feature_availability.csv").read_bytes()).hexdigest()
    if matrix_digest != config["feature_availability_sha256"]:
        raise RuntimeError("The feature-availability matrix changed after freeze.")
    script_digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if script_digest != config["evaluation_script_sha256"]:
        raise RuntimeError("The October evaluation script changed after freeze.")


def restore_preprocessor() -> FreightPreprocessor:
    with (ROOT / "phase3_results" / "training_config.json").open(encoding="utf-8") as file:
        state = json.load(file)
    preprocessor = FreightPreprocessor()
    preprocessor.numeric_medians_ = state["preprocessing_numeric_medians"]
    preprocessor.categories_ = {name: tuple(values) for name, values in state["preprocessing_categories"].items()}
    preprocessor.fallback_categories_ = state["preprocessing_fallback_categories"]
    return preprocessor


def load_october() -> pd.DataFrame:
    rows = pd.read_csv(
        ROOT / "train-test.csv",
        skiprows=range(1, DEVELOPMENT_ROWS + 1),
        nrows=HOLDOUT_ROWS,
        parse_dates=["date"],
    )
    if len(rows) != HOLDOUT_ROWS or not rows["date"].dt.month.eq(10).all():
        raise ValueError("Expected exactly 4,853 October holdout rows.")
    return rows


def assert_predictions(values: np.ndarray, name: str) -> None:
    if values.ndim != 1 or len(values) != HOLDOUT_ROWS or not np.isfinite(values).all():
        raise ValueError(f"{name} predictions are missing, non-finite, or mis-sized.")
    if (values <= 0).any():
        raise ValueError(f"{name} produced non-positive freight rates; no clipping was applied.")


def group_metrics(
    actual: pd.Series,
    predictions: dict[str, pd.Series],
    groups_by_model: dict[str, dict[str, pd.Series]],
) -> pd.DataFrame:
    rows = []
    for model_name, predicted in predictions.items():
        for group_name, labels in groups_by_model[model_name].items():
            for label in labels.dropna().unique():
                mask = labels.eq(label)
                metrics = regression_metrics(actual.loc[mask], predicted.loc[mask])
                rows.append({"model": model_name, "group_type": group_name, "group": str(label), "rows": int(mask.sum()), **metrics})
    return pd.DataFrame(rows)


def main() -> None:
    config = load_frozen_config()
    verify_frozen_artifacts(config)

    history = pd.read_csv(ROOT / "train-test.csv", nrows=DEVELOPMENT_ROWS, parse_dates=["date"])
    if len(history) != DEVELOPMENT_ROWS or history["date"].dt.month.max() != 9:
        raise ValueError("Expected Jan-September development rows before the October slice.")
    october = load_october()
    if october["load_id"].duplicated().any() or history["load_id"].isin(october["load_id"]).any():
        raise ValueError("October holdout IDs must be unique and separate from development IDs.")

    preprocessor = restore_preprocessor()
    features = preprocessor.transform(october)
    if list(features.columns) != config["features"]:
        raise ValueError("Feature order differs from frozen configuration.")
    if set(features.columns).intersection({"load_id", "posted_rate", "market_index", "quote_signal"}):
        raise ValueError("A prohibited column entered the October feature matrix.")
    if not np.isfinite(features.select_dtypes(include="number").to_numpy(dtype=float)).all():
        raise ValueError("October feature matrix contains non-finite numeric values.")
    for column in CATEGORICAL_FEATURES:
        if not isinstance(features[column].dtype, pd.CategoricalDtype):
            raise ValueError(f"October categorical dtype mismatch: {column}")

    median_predictions, _ = historical_median_predictions(history, october)
    predictions: dict[str, pd.Series] = {
        "historical_lane_median": median_predictions["lane_median_with_fallback"]
    }

    original_model = lgb.Booster(model_file=str(ROOT / "phase4_models" / "original_lightgbm.txt"))
    pso_model = lgb.Booster(model_file=str(ROOT / "phase4_models" / "pso_lightgbm.txt"))
    xgb_model = xgb.XGBRegressor(enable_categorical=True)
    xgb_model.load_model(str(ROOT / "phase3_models" / "xgboost_september.json"))

    predictions["original_lightgbm"] = pd.Series(original_model.predict(features), index=october.index)
    predictions["xgboost"] = pd.Series(
        xgb_model.predict(features, iteration_range=(0, xgb_model.best_iteration + 1)), index=october.index
    )
    predictions["pso_lightgbm"] = pd.Series(pso_model.predict(features), index=october.index)

    actual = october["posted_rate"].astype(float)
    for name, prediction in predictions.items():
        assert_predictions(prediction.to_numpy(dtype=float), name)
        if not prediction.index.equals(october.index):
            raise ValueError(f"{name} prediction rows are not aligned to October source rows.")

    comparison_rows = []
    for name, prediction in predictions.items():
        comparison_rows.append({"model": name, "rows": len(october), **regression_metrics(actual, prediction)})
    comparison = pd.DataFrame(comparison_rows)

    jan_aug = history.loc[history["date"].dt.month.le(8)]
    october_lanes = build_features(october)["lane"].astype(str)
    jan_aug_lanes = set(build_features(jan_aug)["lane"].astype(str))
    jan_sep_lanes = set(build_features(history)["lane"].astype(str))
    distance_group = pd.cut(
        october["distance"],
        bins=[0, 500, 1000, 1500, 2000, np.inf],
        labels=["<500", "500-999", "1000-1499", "1500-1999", "2000+"],
        right=False,
    ).astype("string")
    common_groups = {
        "equipment": october["equipment"].astype("string"),
        "distance": distance_group,
    }
    groups_by_model = {}
    for name in predictions:
        lane_history = jan_sep_lanes if name == "historical_lane_median" else jan_aug_lanes
        seen = october_lanes.isin(lane_history)
        groups_by_model[name] = {
            "lane_familiarity": pd.Series(np.where(seen, "seen", "unseen"), index=october.index),
            **common_groups,
        }
    diagnostics = group_metrics(actual, predictions, groups_by_model)

    prediction_frame = october[["load_id", "date", "pickup", "delivery", "equipment", "distance"]].copy()
    prediction_frame["lane_seen_in_jan_aug_models"] = october_lanes.isin(jan_aug_lanes)
    prediction_frame["lane_seen_in_jan_sep_baseline"] = october_lanes.isin(jan_sep_lanes)
    prediction_frame["actual_rate"] = actual
    for name, prediction in predictions.items():
        prediction_frame[f"{name}_prediction"] = prediction
        prediction_frame[f"{name}_absolute_error"] = (actual - prediction).abs()

    large_errors = []
    for name, prediction in predictions.items():
        errors = (actual - prediction).abs()
        for index in errors.nlargest(25).index:
            large_errors.append({
                "model": name,
                "load_id": october.loc[index, "load_id"],
                "lane": f"{october.loc[index, 'pickup']} -> {october.loc[index, 'delivery']}",
                "equipment": october.loc[index, "equipment"],
                "distance": october.loc[index, "distance"],
                "actual_rate": actual.loc[index],
                "predicted_rate": prediction.loc[index],
                "absolute_error": errors.loc[index],
            })

    september = history.loc[history["date"].dt.month.eq(9)]
    drift_rows = []
    for column in ("distance", "weight", "market_index", "quote_signal", "posted_rate"):
        if column in september and column in october:
            for period, frame in (("September", september), ("October", october)):
                values = pd.to_numeric(frame[column], errors="coerce").dropna()
                drift_rows.append({
                    "feature": column,
                    "period": period,
                    "rows": len(values),
                    "missing": int(frame[column].isna().sum()),
                    "median": float(values.median()),
                    "mean": float(values.mean()),
                })
    location_references = {
        "September": history.loc[history["date"].dt.month.le(8)],
        "October": history,
    }
    for period, frame in (("September", september), ("October", october)):
        for equipment, count in frame["equipment"].value_counts().items():
            drift_rows.append({"feature": "equipment_share", "period": period, "group": equipment, "rows": int(count), "share": float(count / len(frame))})
        for endpoint in ("pickup", "delivery"):
            seen_locations = set(location_references[period][endpoint].astype(str))
            unseen_rows = int((~frame[endpoint].astype(str).isin(seen_locations)).sum())
            drift_rows.append({"feature": f"unseen_{endpoint}_share", "period": period, "rows": len(frame), "unseen_rows": unseen_rows, "share": unseen_rows / len(frame)})

    output = ROOT / "phase5_results"
    output.mkdir(exist_ok=True)
    config_digest = hashlib.sha256(FROZEN_CONFIG.read_bytes()).hexdigest()
    comparison["frozen_config_sha256"] = config_digest
    comparison.to_csv(output / "october_model_comparison.csv", index=False)
    diagnostics.to_csv(output / "october_error_slices.csv", index=False)
    prediction_frame.to_csv(output / "october_predictions_internal.csv", index=False)
    pd.DataFrame(large_errors).to_csv(output / "october_largest_errors.csv", index=False)
    pd.DataFrame(drift_rows).to_csv(output / "september_october_drift.csv", index=False)
    (output / "october_evaluation_config.json").write_text(
        json.dumps({"frozen_config_sha256": config_digest, "rows": len(october), "models": comparison.to_dict(orient="records")}, indent=2),
        encoding="utf-8",
    )

    print("October comparison:")
    print(comparison.drop(columns="frozen_config_sha256").to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nSeen/unseen lane metrics:")
    print(diagnostics.loc[diagnostics["group_type"].eq("lane_familiarity")].to_string(index=False))
    print("\nFeature availability:")
    print((ROOT / "phase5_feature_availability.csv").read_text(encoding="utf-8"))
    print("\nSaved October evaluation artifacts in phase5_results/")


if __name__ == "__main__":
    main()
