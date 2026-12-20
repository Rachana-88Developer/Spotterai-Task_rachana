from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from baseline import regression_metrics
from features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, FreightPreprocessor, build_features


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "phase4_results"
MODELS = ROOT / "phase4_models"
DEVELOPMENT_ROWS = 43_147
SEED = 42
UNKNOWN_CATEGORY = "__unknown__"
MASK_FRACTION = 0.10
MAX_TREES = 1_500
EARLY_STOPPING_ROUNDS = 100

DIMENSIONS = {
    "learning_rate": (0.02, 0.12),
    "num_leaves": (15.0, 63.0),
    "max_depth": (4.0, 10.0),
    "min_child_samples": (15.0, 100.0),
    "reg_lambda": (0.0, 10.0),
}


@dataclass(frozen=True)
class SearchDimension:
    name: str
    lower: float
    upper: float


@dataclass
class SwarmResult:
    best_parameters: dict[str, float | int]
    best_fitness: float
    history: pd.DataFrame
    unique_evaluations: int
    requested_evaluations: int


def decode_position(position: np.ndarray) -> dict[str, float | int]:
    values = dict(zip(DIMENSIONS, position))
    depth = int(np.clip(round(values["max_depth"]), 4, 10))
    leaves = int(np.clip(round(values["num_leaves"]), 15, 63))
    leaves = min(leaves, 2**depth)
    return {
        "learning_rate": round(float(np.clip(values["learning_rate"], 0.02, 0.12)), 4),
        "num_leaves": leaves,
        "max_depth": depth,
        "min_child_samples": int(np.clip(round(values["min_child_samples"]), 15, 100)),
        "reg_lambda": round(float(np.clip(values["reg_lambda"], 0.0, 10.0)), 3),
    }


def parameter_key(parameters: dict[str, float | int]) -> tuple[tuple[str, float | int], ...]:
    return tuple(sorted(parameters.items()))


class ParticleSwarmOptimizer:
    def __init__(
        self,
        dimensions: list[SearchDimension],
        particles: int = 6,
        iterations: int = 8,
        max_evaluations: int = 48,
        seed: int = SEED,
        stall_patience: int = 3,
    ) -> None:
        if particles < 1 or iterations < 1 or max_evaluations < 1:
            raise ValueError("PSO budget values must be positive.")
        self.dimensions = dimensions
        self.particles = particles
        self.iterations = iterations
        self.max_evaluations = max_evaluations
        self.seed = seed
        self.stall_patience = stall_patience

    def optimize(
        self,
        fitness: Callable[[dict[str, float | int]], float],
        decode: Callable[[np.ndarray], dict[str, float | int]],
    ) -> SwarmResult:
        rng = np.random.default_rng(self.seed)
        lower = np.array([item.lower for item in self.dimensions], dtype=float)
        upper = np.array([item.upper for item in self.dimensions], dtype=float)
        span = upper - lower
        positions = rng.uniform(lower, upper, size=(self.particles, len(self.dimensions)))
        velocities = rng.uniform(-0.15 * span, 0.15 * span, size=positions.shape)
        personal_positions = positions.copy()
        personal_fitness = np.full(self.particles, np.inf)
        global_position: np.ndarray | None = None
        global_fitness = np.inf
        cache: dict[tuple[tuple[str, float | int], ...], float] = {}
        history: list[dict[str, object]] = []
        stalled_iterations = 0

        for iteration in range(self.iterations):
            previous_best = global_fitness
            for particle in range(self.particles):
                parameters = decode(positions[particle])
                key = parameter_key(parameters)
                cache_hit = key in cache
                if cache_hit:
                    score = cache[key]
                    elapsed = 0.0
                elif len(cache) < self.max_evaluations:
                    started = time.perf_counter()
                    score = float(fitness(parameters))
                    elapsed = time.perf_counter() - started
                    if not np.isfinite(score):
                        raise ValueError("PSO fitness must be finite.")
                    cache[key] = score
                else:
                    break

                if score < personal_fitness[particle]:
                    personal_fitness[particle] = score
                    personal_positions[particle] = positions[particle].copy()
                if score < global_fitness:
                    global_fitness = score
                    global_position = positions[particle].copy()

                row: dict[str, object] = {
                    "iteration": iteration + 1,
                    "particle": particle + 1,
                    "parameters": json.dumps(parameters, sort_keys=True),
                    "fitness_mae": score,
                    "cache_hit": cache_hit,
                    "unique_evaluations": len(cache),
                    "global_best_mae": global_fitness,
                    "evaluation_seconds": elapsed,
                }
                for index, dimension in enumerate(self.dimensions):
                    row[f"position_{dimension.name}"] = float(positions[particle, index])
                    row[f"velocity_{dimension.name}"] = float(velocities[particle, index])
                history.append(row)

            if global_position is None:
                raise RuntimeError("PSO did not evaluate any candidates.")
            if previous_best - global_fitness > 1e-4:
                stalled_iterations = 0
            else:
                stalled_iterations += 1
            if stalled_iterations >= self.stall_patience or len(cache) >= self.max_evaluations:
                break

            r_personal = rng.random(positions.shape)
            r_global = rng.random(positions.shape)
            velocities = (
                0.72 * velocities
                + 1.49 * r_personal * (personal_positions - positions)
                + 1.49 * r_global * (global_position - positions)
            )
            velocities = np.clip(velocities, -0.2 * span, 0.2 * span)
            positions = np.clip(positions + velocities, lower, upper)

        best_parameters = decode(global_position)
        return SwarmResult(
            best_parameters=best_parameters,
            best_fitness=float(global_fitness),
            history=pd.DataFrame(history),
            unique_evaluations=len(cache),
            requested_evaluations=len(history),
        )


def load_development_data() -> pd.DataFrame:
    data = pd.read_csv(ROOT / "train-test.csv", nrows=DEVELOPMENT_ROWS, parse_dates=["date"])
    if len(data) != DEVELOPMENT_ROWS or data["date"].dt.month.max() != 9:
        raise ValueError("Development reader must stop after September and before October rows.")
    if data["date"].dt.month.max() > 9:
        raise ValueError("October must not enter the Phase 4 experiment.")
    return data


def temporal_folds(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    month = data["date"].dt.month
    folds = {
        "fit": data.loc[month.le(5)].copy(),
        "early_stop": data.loc[month.eq(6)].copy(),
        "fitness": data.loc[month.isin([7, 8])].copy(),
        "september": data.loc[month.eq(9)].copy(),
    }
    expected = {"fit": 24_023, "early_stop": 4_783, "fitness": 9_671, "september": 4_670}
    actual = {name: len(frame) for name, frame in folds.items()}
    if actual != expected:
        raise ValueError(f"Unexpected Phase 4 temporal folds: {actual}")
    return folds


def prepare_features(
    preprocessor: FreightPreprocessor,
    fit: pd.DataFrame,
    later_frames: list[pd.DataFrame],
    strategy: str,
    seed: int,
) -> list[pd.DataFrame]:
    features = [preprocessor.fit_transform(fit)]
    features.extend(preprocessor.transform(frame) for frame in later_frames)

    if strategy == "explicit_unknown":
        fit_lanes = set(build_features(fit)["lane"].astype(str))
        for frame_features in features:
            lane = frame_features["lane"].cat.add_categories([UNKNOWN_CATEGORY])
            frame_features["lane"] = lane

        rng = np.random.default_rng(seed)
        masked_rows = rng.random(len(features[0])) < MASK_FRACTION
        features[0].loc[features[0].index[masked_rows], "lane"] = UNKNOWN_CATEGORY
        for frame, frame_features in zip(later_frames, features[1:]):
            lanes = build_features(frame)["lane"].astype(str)
            unknown_rows = ~lanes.isin(fit_lanes)
            frame_features.loc[unknown_rows, "lane"] = UNKNOWN_CATEGORY
    elif strategy == "lane_free_fallback":
        features = [frame.drop(columns="lane") for frame in features]
    elif strategy != "most_frequent_fallback":
        raise ValueError(f"Unknown category strategy: {strategy}")

    return features


def lightgbm_parameters(
    tuned: dict[str, float | int], base: dict[str, object] | None = None, n_estimators: int = MAX_TREES
) -> dict[str, object]:
    params: dict[str, object] = {
        "objective": "regression",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": -1,
        "n_estimators": n_estimators,
        "min_child_samples": 30,
        "reg_lambda": 0.0,
        "random_state": SEED,
        "n_jobs": -1,
        "verbosity": -1,
    }
    if base:
        for name in ("learning_rate", "num_leaves", "max_depth", "min_child_samples", "reg_lambda"):
            if name in base:
                params[name] = base[name]
    params.update(tuned)
    params["n_estimators"] = n_estimators
    params["random_state"] = SEED
    return params


def fit_with_early_stopping(
    parameters: dict[str, object],
    training_features: pd.DataFrame,
    training_target: pd.Series,
    early_features: pd.DataFrame,
    early_target: pd.Series,
) -> tuple[LGBMRegressor, int, float]:
    model = LGBMRegressor(**parameters)
    started = time.perf_counter()
    model.fit(
        training_features,
        training_target,
        eval_X=early_features,
        eval_y=early_target,
        eval_metric="l1",
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    elapsed = time.perf_counter() - started
    return model, max(1, int(model.best_iteration_ or parameters["n_estimators"])), elapsed


def build_lane_stress_test(data: pd.DataFrame, base_parameters: dict[str, object]) -> tuple[pd.DataFrame, dict[str, object]]:
    months = data["date"].dt.month
    early_training = data.loc[months.le(3)].copy()
    early_stopping = data.loc[months.eq(4)].copy()
    stress_period = data.loc[months.eq(5)].copy()
    all_lanes = build_features(early_training)["lane"].astype(str).unique()
    rng = np.random.default_rng(SEED)
    lane_count = max(1, int(round(len(all_lanes) * 0.15)))
    heldout_lanes = set(rng.choice(np.sort(all_lanes), size=lane_count, replace=False))

    def selected(frame: pd.DataFrame) -> pd.Series:
        return build_features(frame)["lane"].astype(str).isin(heldout_lanes)

    training = early_training.loc[~selected(early_training)].copy()
    stop = early_stopping.loc[~selected(early_stopping)].copy()
    evaluation = stress_period.loc[selected(stress_period)].copy()
    if len(evaluation) < 100:
        raise ValueError("Lane stress test produced too few May records; review the held-out route sample.")
    if set(build_features(training)["lane"].astype(str)).intersection(heldout_lanes):
        raise ValueError("Held-out lanes leaked into lane stress training records.")

    results = []
    strategies = ("most_frequent_fallback", "explicit_unknown", "lane_free_fallback")
    reference_prediction: np.ndarray | None = None
    for strategy in strategies:
        preprocessor = FreightPreprocessor()
        train_x, stop_x, evaluation_x = prepare_features(
            preprocessor, training, [stop, evaluation], strategy, SEED
        )
        params = lightgbm_parameters({}, base_parameters)
        model, _, _ = fit_with_early_stopping(
            params,
            train_x,
            training["posted_rate"].astype(float),
            stop_x,
            stop["posted_rate"].astype(float),
        )
        prediction = model.predict(evaluation_x, num_iteration=model.best_iteration_)
        assert_finite_predictions(prediction, len(evaluation), f"lane stress {strategy}")
        if reference_prediction is None:
            reference_prediction = prediction.copy()
        max_prediction_delta = float(np.max(np.abs(prediction - reference_prediction)))
        importance = dict(
            zip(model.booster_.feature_name(), model.booster_.feature_importance(importance_type="gain"))
        )
        unknown_training_rows = (
            int(train_x["lane"].astype(str).eq(UNKNOWN_CATEGORY).sum())
            if "lane" in train_x
            else 0
        )
        metrics = regression_metrics(evaluation["posted_rate"], pd.Series(prediction, index=evaluation.index))
        results.append(
            {
                "strategy": strategy,
                "rows": len(evaluation),
                "heldout_lanes": len(set(build_features(evaluation)["lane"].astype(str))),
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "r2": metrics["r2"],
                "best_iteration": int(model.best_iteration_),
                "lane_gain": float(importance.get("lane", 0.0)),
                "unknown_training_rows": unknown_training_rows,
                "max_prediction_delta_vs_mode": max_prediction_delta,
                "fit_rows": len(training),
                "early_stop_rows": len(stop),
            }
        )
    return pd.DataFrame(results).sort_values("mae"), {
        "heldout_lanes": lane_count,
        "evaluation_rows": len(evaluation),
        "training_rows": len(training),
        "early_stop_rows": len(stop),
    }


def assert_finite_predictions(prediction: np.ndarray, expected_rows: int, name: str) -> None:
    values = np.asarray(prediction, dtype=float)
    if values.ndim != 1 or len(values) != expected_rows or not np.isfinite(values).all():
        raise ValueError(f"{name} predictions have invalid shape or contain non-finite values.")


def load_phase3_parameters() -> dict[str, object]:
    config_path = ROOT / "phase3_results" / "training_config.json"
    with config_path.open(encoding="utf-8") as file:
        return json.load(file)["lightgbm"]


def main() -> None:
    started = time.perf_counter()
    development = load_development_data()
    folds = temporal_folds(development)
    base_parameters = load_phase3_parameters()

    stress_results, stress_counts = build_lane_stress_test(development, base_parameters)
    category_strategy = str(stress_results.iloc[0]["strategy"])
    print("Lane-held-out May stress test:")
    print(stress_results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("Selected category strategy for PSO:", category_strategy, stress_counts)

    preprocessor = FreightPreprocessor()
    fit_x, early_x, fitness_x = prepare_features(
        preprocessor,
        folds["fit"],
        [folds["early_stop"], folds["fitness"]],
        category_strategy,
        SEED,
    )
    fit_y = folds["fit"]["posted_rate"].astype(float)
    early_y = folds["early_stop"]["posted_rate"].astype(float)
    fitness_y = folds["fitness"]["posted_rate"].astype(float)
    candidate_details: dict[tuple[tuple[str, float | int], ...], dict[str, object]] = {}

    def fitness(parameters: dict[str, float | int]) -> float:
        params = lightgbm_parameters(parameters, base_parameters)
        model, best_iteration, fit_seconds = fit_with_early_stopping(
            params, fit_x, fit_y, early_x, early_y
        )
        prediction = model.predict(fitness_x, num_iteration=model.best_iteration_)
        assert_finite_predictions(prediction, len(fitness_y), "PSO fitness")
        score = regression_metrics(fitness_y, pd.Series(prediction, index=fitness_y.index))["mae"]
        candidate_details[parameter_key(parameters)] = {
            "best_iteration": best_iteration,
            "training_seconds": fit_seconds,
        }
        return score

    dimensions = [SearchDimension(name, *bounds) for name, bounds in DIMENSIONS.items()]
    optimizer = ParticleSwarmOptimizer(dimensions, particles=6, iterations=8, max_evaluations=48, seed=SEED)
    optimization_started = time.perf_counter()
    result = optimizer.optimize(fitness, decode_position)
    optimization_seconds = time.perf_counter() - optimization_started
    best_details = candidate_details[parameter_key(result.best_parameters)]
    best_inner_iteration = int(best_details["best_iteration"])

    original_params = lightgbm_parameters({}, base_parameters)
    original_inner_model, original_inner_iteration, original_inner_seconds = fit_with_early_stopping(
        original_params, fit_x, fit_y, early_x, early_y
    )
    original_full = LGBMRegressor(**lightgbm_parameters({}, base_parameters, original_inner_iteration))
    original_started = time.perf_counter()
    full_months = development["date"].dt.month
    jan_aug = development.loc[full_months.le(8)].copy()
    september = development.loc[full_months.eq(9)].copy()
    final_preprocessor = FreightPreprocessor()
    final_train_x, final_sep_x = prepare_features(
        final_preprocessor, jan_aug, [september], category_strategy, SEED + 100
    )
    original_full.fit(final_train_x, jan_aug["posted_rate"].astype(float))
    original_full_seconds = time.perf_counter() - original_started
    original_prediction = original_full.predict(final_sep_x)
    assert_finite_predictions(original_prediction, len(september), "original LightGBM")

    pso_full = LGBMRegressor(**lightgbm_parameters(result.best_parameters, base_parameters, best_inner_iteration))
    pso_started = time.perf_counter()
    pso_full.fit(final_train_x, jan_aug["posted_rate"].astype(float))
    pso_full_seconds = time.perf_counter() - pso_started
    pso_prediction = pso_full.predict(final_sep_x)
    assert_finite_predictions(pso_prediction, len(september), "PSO LightGBM")

    # Replace comparison metrics with the fair fixed-round Jan-Aug/September runs.
    fair_predictions = {
        "original_lightgbm": pd.Series(original_prediction, index=september.index),
        "pso_lightgbm": pd.Series(pso_prediction, index=september.index),
    }
    fair_rows = []
    for name, params, rounds, elapsed in (
        ("original_lightgbm", original_params, original_inner_iteration, original_full_seconds),
        ("pso_lightgbm", lightgbm_parameters(result.best_parameters, base_parameters, best_inner_iteration), best_inner_iteration, pso_full_seconds),
    ):
        metrics = regression_metrics(september["posted_rate"], fair_predictions[name])
        fair_rows.append(
            {
                "model": name,
                "rows": len(september),
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "r2": metrics["r2"],
                "training_seconds": elapsed,
                "fixed_boosting_rounds": rounds,
                "category_strategy": category_strategy,
                "parameters": json.dumps(params, sort_keys=True, default=str),
            }
        )
    original_mae = fair_rows[0]["mae"]
    for row in fair_rows:
        improvement = original_mae - row["mae"]
        row["mae_improvement_vs_original"] = improvement
        row["mae_improvement_pct_vs_original"] = 100 * improvement / original_mae
    comparison = pd.DataFrame(fair_rows)

    prediction_frame = september[["load_id", "date", "pickup", "delivery", "equipment", "distance"]].copy()
    prediction_frame["actual_rate"] = september["posted_rate"]
    train_lanes = set(build_features(jan_aug)["lane"].astype(str))
    lane_seen = pd.Series(
        build_features(september)["lane"].astype(str).isin(train_lanes).to_numpy(), index=september.index
    )
    prediction_frame["lane_seen_in_jan_aug"] = lane_seen
    for name, prediction in fair_predictions.items():
        prediction_frame[f"{name}_prediction"] = prediction
        prediction_frame[f"{name}_absolute_error"] = (september["posted_rate"] - prediction).abs()

    diagnostics_rows = []
    segment_labels = {
        "lane_familiarity": lane_seen.map({True: "seen", False: "unseen"}),
        "equipment": september["equipment"].astype("string"),
        "distance": pd.cut(
            september["distance"],
            bins=[0, 500, 1000, 1500, 2000, np.inf],
            labels=["<500", "500-999", "1000-1499", "1500-1999", "2000+"],
            right=False,
        ).astype("string"),
    }
    for name, prediction in fair_predictions.items():
        for segment_type, labels in segment_labels.items():
            for label in labels.dropna().unique():
                mask = labels.eq(label)
                metrics = regression_metrics(september.loc[mask, "posted_rate"], prediction.loc[mask])
                diagnostics_rows.append(
                    {"model": name, "segment_type": segment_type, "segment": str(label), "rows": int(mask.sum()), **metrics}
                )
    diagnostics = pd.DataFrame(diagnostics_rows)

    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    result.history.to_csv(RESULTS / "pso_optimization_history.csv", index=False)
    stress_results.to_csv(RESULTS / "lane_category_stress_test.csv", index=False)
    comparison.to_csv(RESULTS / "pso_model_comparison.csv", index=False)
    prediction_frame.to_csv(RESULTS / "pso_september_predictions.csv", index=False)
    diagnostics.to_csv(RESULTS / "pso_september_error_slices.csv", index=False)
    largest = []
    for name, prediction in fair_predictions.items():
        errors = (september["posted_rate"] - prediction).abs()
        for index in errors.nlargest(20).index:
            largest.append(
                {
                    "model": name,
                    "load_id": september.loc[index, "load_id"],
                    "lane": f"{september.loc[index, 'pickup']} -> {september.loc[index, 'delivery']}",
                    "actual_rate": september.loc[index, "posted_rate"],
                    "predicted_rate": prediction.loc[index],
                    "absolute_error": errors.loc[index],
                }
            )
    pd.DataFrame(largest).to_csv(RESULTS / "pso_september_largest_errors.csv", index=False)

    original_full.booster_.save_model(str(MODELS / "original_lightgbm.txt"))
    pso_full.booster_.save_model(str(MODELS / "pso_lightgbm.txt"))
    loaded_original = lgb.Booster(model_file=str(MODELS / "original_lightgbm.txt"))
    loaded_pso = lgb.Booster(model_file=str(MODELS / "pso_lightgbm.txt"))
    if not np.allclose(loaded_original.predict(final_sep_x), original_prediction, atol=1e-6):
        raise RuntimeError("Original LightGBM artifact did not reproduce its September predictions.")
    if not np.allclose(loaded_pso.predict(final_sep_x), pso_prediction, atol=1e-6):
        raise RuntimeError("PSO LightGBM artifact did not reproduce its September predictions.")

    best_record = {
        "best_parameters": result.best_parameters,
        "best_inner_fitness_mae_july_august": result.best_fitness,
        "best_candidate_rounds_selected_on_june": best_inner_iteration,
        "unique_candidate_evaluations": result.unique_evaluations,
        "candidate_requests_including_cache_hits": result.requested_evaluations,
        "optimization_seconds": optimization_seconds,
    }
    (RESULTS / "pso_best_parameters.json").write_text(json.dumps(best_record, indent=2), encoding="utf-8")
    config = {
        "seed": SEED,
        "particles": 6,
        "maximum_iterations": 8,
        "actual_iterations": int(result.history["iteration"].max()),
        "maximum_unique_evaluations": 48,
        "actual_unique_evaluations": result.unique_evaluations,
        "actual_particle_requests": result.requested_evaluations,
        "early_stop_patience_iterations": optimizer.stall_patience,
        "search_bounds": DIMENSIONS,
        "pso_update": {
            "inertia": 0.72,
            "personal_best_weight": 1.49,
            "global_best_weight": 1.49,
            "velocity_limit_fraction_of_range": 0.2,
        },
        "tree_budget": MAX_TREES,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "explicit_unknown_lane_mask_fraction": MASK_FRACTION,
        "stress_test_lane_holdout_fraction": 0.15,
        "fitness_protocol": "Jan-May fit; June MAE early stopping; July-August MAE fitness",
        "comparison_protocol": "Jan-Aug fit; boosting rounds selected on Jan-May/June; September evaluation",
        "October_accessed": False,
        "final_validation_csv_accessed": False,
        "development_rows_loaded": len(development),
        "temporal_fold_rows": {name: len(frame) for name, frame in folds.items()},
        "category_stress": stress_counts,
        "selected_category_strategy": category_strategy,
        "category_stress_results": stress_results.to_dict(orient="records"),
        "preprocessing_numeric_medians": final_preprocessor.numeric_medians_,
        "preprocessing_categories": {key: list(value) for key, value in final_preprocessor.categories_.items()},
        "preprocessing_fallback_categories": final_preprocessor.fallback_categories_,
        "phase3_reference_september_mae": 149.94037613626298,
        "original_june_selected_rounds": original_inner_iteration,
        "original_june_selection_seconds": original_inner_seconds,
        "pso_june_selection_seconds": best_details["training_seconds"],
        "total_optimization_seconds": optimization_seconds,
        "feature_columns": list(FEATURE_COLUMNS) if category_strategy != "lane_free_fallback" else [c for c in FEATURE_COLUMNS if c != "lane"],
        "excluded_columns": ["load_id", "posted_rate", "market_index", "quote_signal"],
        "original_lightgbm_parameters": lightgbm_parameters({}, base_parameters, original_inner_iteration),
        "pso_lightgbm_parameters": lightgbm_parameters(result.best_parameters, base_parameters, best_inner_iteration),
        "lightgbm_version": lgb.__version__,
    }
    (RESULTS / "pso_experiment_config.json").write_text(
        json.dumps(config, indent=2, default=str), encoding="utf-8"
    )

    print("\nPSO:", best_record)
    print("\nSeptember fixed-round comparison:")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nSeptember lane MAE:")
    print(
        diagnostics.loc[diagnostics["segment_type"].eq("lane_familiarity"),
                        ["model", "segment", "rows", "mae", "rmse"]].to_string(index=False)
    )
    print("\nSaved Phase 4 results and model artifacts.")
    print(f"Total Phase 4 runtime: {time.perf_counter() - started:.1f} seconds")


if __name__ == "__main__":
    main()