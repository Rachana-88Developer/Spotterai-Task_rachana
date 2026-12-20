from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, FreightPreprocessor


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "final_model"
PREDICTION_FILE = ROOT / "validation_predictions.csv"
DECEMBER_FILE = ROOT / "december_predictions.csv"
INTEGRITY_FILE = ROOT / "submission_integrity.json"
EXPECTED_TRAINING_ROWS = 48_000
EXPECTED_VALIDATION_ROWS = 12_000
EXPECTED_DECEMBER_ROWS = 31
OUTPUT_COLUMNS = ["load_id", "predicted_rate"]
DECEMBER_COLUMNS = [
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "date",
    "predicted_rate",
]
SOURCE_FILES = [
    "train-test.csv",
    "validation.csv",
    "validation-predictions-template.csv",
    "december-chart-inputs.csv",
    "score.py",
    "readme.md",
    "freight-rate-ml-assessment-1-.pdf",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes() -> dict[str, str]:
    return {name: sha256(ROOT / name) for name in SOURCE_FILES}


def load_frozen_parameters() -> tuple[dict[str, object], dict]:
    config_path = ROOT / "phase4_results" / "pso_experiment_config.json"
    best_path = ROOT / "phase4_results" / "pso_best_parameters.json"
    with config_path.open(encoding="utf-8") as file:
        experiment = json.load(file)
    with best_path.open(encoding="utf-8") as file:
        best = json.load(file)

    parameters = experiment["pso_lightgbm_parameters"]
    if parameters["n_estimators"] != 143 or parameters["random_state"] != 42:
        raise ValueError("The saved PSO parameters do not match the frozen 143-round model.")
    for name, value in best["best_parameters"].items():
        if parameters[name] != value:
            raise ValueError(f"Saved PSO configuration mismatch for {name}.")
    return parameters, experiment


def preprocessing_metadata(preprocessor: FreightPreprocessor, training: pd.DataFrame) -> dict:
    return {
        "training_rows": len(training),
        "training_period": [str(training["date"].min().date()), str(training["date"].max().date())],
        "features": list(FEATURE_COLUMNS),
        "excluded_predictors": [
            "load_id",
            "posted_rate",
            "pickup_lat",
            "pickup_lon",
            "delivery_lat",
            "delivery_lon",
            "market_index",
            "quote_signal",
        ],
        "categorical_strategy": "Most-frequent category learned from all labeled training rows for unseen values.",
        "numeric_medians": preprocessor.numeric_medians_,
        "categories": {name: list(values) for name, values in preprocessor.categories_.items()},
        "fallback_categories": preprocessor.fallback_categories_,
    }


def restore_preprocessor(metadata: dict) -> FreightPreprocessor:
    preprocessor = FreightPreprocessor()
    preprocessor.numeric_medians_ = {
        name: float(value) for name, value in metadata["numeric_medians"].items()
    }
    preprocessor.categories_ = {
        name: tuple(values) for name, values in metadata["categories"].items()
    }
    preprocessor.fallback_categories_ = metadata["fallback_categories"]
    return preprocessor


def assert_feature_frame(features: pd.DataFrame, expected_rows: int) -> None:
    forbidden = {"load_id", "posted_rate", "market_index", "quote_signal"}
    if list(features.columns) != list(FEATURE_COLUMNS) or forbidden.intersection(features.columns):
        raise ValueError("Feature schema contains forbidden fields or is out of order.")
    if len(features) != expected_rows:
        raise ValueError("Feature row count does not match the source data.")
    numeric = features.select_dtypes(include="number").to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Feature matrix contains non-finite numeric values.")
    if any(not isinstance(features[column].dtype, pd.CategoricalDtype) for column in CATEGORICAL_FEATURES):
        raise ValueError("Categorical feature encoding is inconsistent.")


def assert_predictions(values: np.ndarray, expected_rows: int, name: str) -> None:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) != expected_rows or not np.isfinite(values).all():
        raise ValueError(f"{name} predictions have invalid shape or contain non-finite values.")
    if (values <= 0).any():
        raise ValueError(f"{name} generated non-positive rates; predictions will not be clipped.")


def verify_december_scenario(frame: pd.DataFrame) -> None:
    expected_dates = set(pd.date_range("2025-12-01", "2025-12-31", freq="D"))
    dates = pd.to_datetime(frame["date"], errors="coerce")
    checks = (
        len(frame) == EXPECTED_DECEMBER_ROWS,
        set(dates) == expected_dates,
        frame["pickup"].eq("Lexington").all(),
        frame["delivery"].eq("Fort Wayne").all(),
        np.isclose(pd.to_numeric(frame["distance"], errors="coerce"), 360).all(),
        frame["equipment"].eq("Dry Van").all(),
        np.isclose(pd.to_numeric(frame["weight"], errors="coerce"), 32_000).all(),
    )
    if not all(checks):
        raise ValueError("December source rows do not match the fixed assessment scenario.")


def main() -> None:
    sources_before = source_hashes()
    training = pd.read_csv(ROOT / "train-test.csv", parse_dates=["date"])
    validation = pd.read_csv(ROOT / "validation.csv", parse_dates=["date"])
    template = pd.read_csv(ROOT / "validation-predictions-template.csv", dtype={"load_id": str})
    december = pd.read_csv(ROOT / "december-chart-inputs.csv")

    if len(training) != EXPECTED_TRAINING_ROWS:
        raise ValueError(f"Expected {EXPECTED_TRAINING_ROWS:,} labeled training rows.")
    if len(validation) != EXPECTED_VALIDATION_ROWS:
        raise ValueError(f"Expected {EXPECTED_VALIDATION_ROWS:,} validation rows.")
    if len(template) != EXPECTED_VALIDATION_ROWS:
        raise ValueError("Prediction template has an unexpected number of rows.")
    if training["posted_rate"].isna().any() or not np.isfinite(training["posted_rate"].to_numpy(dtype=float)).all():
        raise ValueError("Training target contains missing or non-finite values.")
    if training["load_id"].duplicated().any() or validation["load_id"].duplicated().any():
        raise ValueError("Training or validation load IDs are not unique.")
    if template["load_id"].duplicated().any():
        raise ValueError("Prediction template contains duplicate load IDs.")
    if set(validation["load_id"].astype(str)) != set(template["load_id"].astype(str)):
        raise ValueError("Validation IDs do not exactly match the prediction template.")
    if list(december.columns) != DECEMBER_COLUMNS:
        raise ValueError("December input columns do not match the expected source schema.")
    verify_december_scenario(december)

    parameters, experiment = load_frozen_parameters()
    preprocessor = FreightPreprocessor().fit(training)
    training_features = preprocessor.transform(training)
    validation_features = preprocessor.transform(validation)
    december_features = preprocessor.transform(december)
    assert_feature_frame(training_features, EXPECTED_TRAINING_ROWS)
    assert_feature_frame(validation_features, EXPECTED_VALIDATION_ROWS)
    assert_feature_frame(december_features, EXPECTED_DECEMBER_ROWS)

    MODEL_DIR.mkdir(exist_ok=True)
    model_path = MODEL_DIR / "final_pso_lightgbm.txt"
    preprocessing_path = MODEL_DIR / "final_preprocessing.json"
    config_path = MODEL_DIR / "final_model_config.json"

    model = lgb.LGBMRegressor(**parameters)
    started = time.perf_counter()
    model.fit(training_features, training["posted_rate"].astype(float))
    training_seconds = time.perf_counter() - started
    model.booster_.save_model(str(model_path))

    metadata = preprocessing_metadata(preprocessor, training)
    preprocessing_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    config = {
        "algorithm": "PSO-Optimized LightGBM",
        "parameters": parameters,
        "boosting_rounds": parameters["n_estimators"],
        "random_state": parameters["random_state"],
        "training_rows": len(training),
        "validation_prediction_rows": len(validation),
        "training_seconds": training_seconds,
        "lightgbm_version": lgb.__version__,
        "source_pso_config": "phase4_results/pso_experiment_config.json",
        "source_pso_best_parameters": "phase4_results/pso_best_parameters.json",
        "phase5_october_metrics_are_not_final_retrained_metrics": True,
        "features": list(FEATURE_COLUMNS),
        "excluded_predictors": metadata["excluded_predictors"],
        "preprocessing_file": preprocessing_path.name,
        "model_file": model_path.name,
        "phase4_fitness_protocol": experiment["fitness_protocol"],
    }
    config_path.write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")

    loaded_preprocessor = restore_preprocessor(json.loads(preprocessing_path.read_text(encoding="utf-8")))
    pd.testing.assert_frame_equal(
        preprocessor.transform(validation.head(100)),
        loaded_preprocessor.transform(validation.head(100)),
    )
    loaded_model = lgb.Booster(model_file=str(model_path))
    validation_model_predictions = model.predict(validation_features)
    validation_predictions = loaded_model.predict(loaded_preprocessor.transform(validation))
    if not np.allclose(validation_model_predictions, validation_predictions, rtol=0, atol=1e-10):
        raise RuntimeError("Reloaded model predictions differ from the trained model.")
    assert_predictions(validation_predictions, EXPECTED_VALIDATION_ROWS, "validation")

    prediction_frame = pd.DataFrame(
        {"load_id": validation["load_id"].astype(str), "predicted_rate": validation_predictions}
    )
    aligned = template[["load_id"]].merge(
        prediction_frame,
        on="load_id",
        how="left",
        sort=False,
        validate="one_to_one",
    )
    if aligned["predicted_rate"].isna().any():
        raise ValueError("One or more template IDs did not receive a prediction.")
    if aligned["load_id"].tolist() != template["load_id"].astype(str).tolist():
        raise ValueError("Prediction IDs are not in template order.")
    aligned = aligned.loc[:, OUTPUT_COLUMNS]
    aligned.to_csv(PREDICTION_FILE, index=False)

    december_predictions = loaded_model.predict(loaded_preprocessor.transform(december))
    assert_predictions(december_predictions, EXPECTED_DECEMBER_ROWS, "December")
    completed_december = december.copy()
    completed_december["predicted_rate"] = december_predictions
    if list(completed_december.columns) != DECEMBER_COLUMNS:
        raise ValueError("Completed December output has an incorrect column schema.")
    DECEMBER_FILE.parent.mkdir(exist_ok=True)
    completed_december.to_csv(DECEMBER_FILE, index=False)

    validation_check = pd.read_csv(PREDICTION_FILE, dtype={"load_id": str})
    december_check = pd.read_csv(DECEMBER_FILE)
    if list(validation_check.columns) != OUTPUT_COLUMNS or len(validation_check) != EXPECTED_VALIDATION_ROWS:
        raise ValueError("Final validation CSV failed schema or row-count verification.")
    if list(december_check.columns) != DECEMBER_COLUMNS or len(december_check) != EXPECTED_DECEMBER_ROWS:
        raise ValueError("Completed December CSV failed schema or row-count verification.")
    pd.testing.assert_frame_equal(
        december[DECEMBER_COLUMNS[:-1]],
        december_check[DECEMBER_COLUMNS[:-1]],
        check_dtype=False,
    )

    scorer = subprocess.run(
        [
            sys.executable,
            str(ROOT / "score.py"),
            "--predictions",
            str(PREDICTION_FILE),
            "--december-predictions",
            str(DECEMBER_FILE),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    chart_path = ROOT / "scorer_results" / "candidate_december.png"
    if not chart_path.is_file() or chart_path.stat().st_size == 0:
        raise RuntimeError("Official scorer did not create its expected December chart.")

    sources_after = source_hashes()
    if sources_before != sources_after:
        changed = [name for name in SOURCE_FILES if sources_before[name] != sources_after[name]]
        raise RuntimeError(f"Original assessment files changed: {changed}")

    integrity = {
        "checks": {
            "training_rows_48000": len(training) == EXPECTED_TRAINING_ROWS,
            "validation_rows_12000": len(validation_check) == EXPECTED_VALIDATION_ROWS,
            "template_ids_exact_and_aligned": validation_check["load_id"].tolist() == template["load_id"].astype(str).tolist(),
            "validation_predictions_unique_finite_positive": bool(not validation_check["load_id"].duplicated().any()
            and np.isfinite(validation_check["predicted_rate"]).all()
            and validation_check["predicted_rate"].gt(0).all()),
            "december_rows_31_and_schema_exact": len(december_check) == EXPECTED_DECEMBER_ROWS
            and list(december_check.columns) == DECEMBER_COLUMNS,
            "december_fixed_inputs_preserved": True,
            "model_and_preprocessing_reload_consistent": True,
            "features_match_approved_schema": bool(list(validation_features.columns) == list(FEATURE_COLUMNS)),
            "target_and_ids_excluded_from_features": bool(not {"load_id", "posted_rate"}.intersection(validation_features.columns)),
            "original_assessment_files_unchanged": bool(sources_before == sources_after),
            "official_scorer_completed": bool(scorer.returncode == 0 and chart_path.is_file()),
        },
        "source_sha256_before_and_after": {"before": sources_before, "after": sources_after},
        "scorer_stdout": scorer.stdout.strip(),
        "chart": str(chart_path.relative_to(ROOT)),
        "final_model": str(model_path.relative_to(ROOT)),
        "validation_predictions": str(PREDICTION_FILE.relative_to(ROOT)),
        "december_predictions": str(DECEMBER_FILE.relative_to(ROOT)),
    }
    if not all(integrity["checks"].values()):
        raise RuntimeError("One or more final submission integrity checks failed.")
    INTEGRITY_FILE.write_text(json.dumps(integrity, indent=2), encoding="utf-8")

    print(f"Trained final model on {len(training):,} labeled rows in {training_seconds:.2f}s.")
    print("Final model parameters:", json.dumps(parameters, sort_keys=True))
    print(f"Wrote {len(validation_check):,} template-aligned validation predictions.")
    print(f"Wrote {len(december_check)} December predictions to {DECEMBER_FILE.name}.")
    print("\nOfficial scorer output:")
    print(scorer.stdout.strip())
    print("All source files unchanged; submission integrity checks passed.")


if __name__ == "__main__":
    main()
