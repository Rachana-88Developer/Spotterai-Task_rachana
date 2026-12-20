import hashlib
import json
import unittest
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from baseline import EXPECTED_SPLIT_COUNTS, chronological_split
from features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, FreightPreprocessor, build_features
from finalize_submission import (
    DECEMBER_COLUMNS,
    DECEMBER_FILE,
    MODEL_DIR,
    OUTPUT_COLUMNS,
    PREDICTION_FILE,
    ROOT,
    restore_preprocessor,
    source_hashes,
)
from phase5_evaluate import DEVELOPMENT_ROWS, HOLDOUT_ROWS, load_frozen_config
from pso import (
    DEVELOPMENT_ROWS as PSO_DEVELOPMENT_ROWS,
    DIMENSIONS,
    ParticleSwarmOptimizer,
    SearchDimension,
    decode_position,
    load_development_data,
    temporal_folds,
)


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "load_id": ["A", "B", "C"],
            "pickup": ["Lexington", "Fort Wayne", "Lexington"],
            "delivery": ["Fort Wayne", "Lexington", "Fort Wayne"],
            "distance": [360, 420, 360],
            "equipment": ["Dry Van", "Reefer", "Dry Van"],
            "weight": [1000, -200, None],
            "date": ["2025-08-01", "2025-08-02", "2025-08-03"],
            "posted_rate": [700, 800, 900],
        }
    )


class PreprocessingTests(unittest.TestCase):
    def test_feature_schema_and_unknown_categories(self) -> None:
        training = sample_frame()
        preprocessor = FreightPreprocessor().fit(training)
        inference = pd.DataFrame(
            {
                "pickup": ["New City"],
                "delivery": ["Other City"],
                "distance": [360],
                "equipment": ["New Equipment"],
                "weight": [None],
                "date": ["2025-09-01"],
            }
        )
        transformed = preprocessor.transform(inference)
        self.assertEqual(list(transformed.columns), list(FEATURE_COLUMNS))
        self.assertNotIn("load_id", transformed.columns)
        self.assertNotIn("posted_rate", transformed.columns)
        for column in CATEGORICAL_FEATURES:
            self.assertEqual(transformed[column].iloc[0], preprocessor.fallback_categories_[column])
            self.assertIn(transformed[column].iloc[0], preprocessor.categories_[column])

    def test_invalid_and_missing_weights_use_training_median(self) -> None:
        training = sample_frame()
        preprocessor = FreightPreprocessor().fit(training)
        transformed = preprocessor.transform(training)
        self.assertEqual(preprocessor.numeric_medians_["weight"], 1000.0)
        self.assertEqual(transformed["weight"].tolist(), [1000.0, 1000.0, 1000.0])
        self.assertEqual(transformed["weight_invalid"].tolist(), [0.0, 1.0, 0.0])
        self.assertEqual(transformed["weight_missing"].tolist(), [0.0, 0.0, 1.0])
        self.assertTrue(transformed.select_dtypes(include="number").notna().all().all())

    def test_missing_categories_and_december_schema(self) -> None:
        training = sample_frame()
        training.loc[0, ["pickup", "delivery", "equipment"]] = None
        preprocessor = FreightPreprocessor().fit(training)
        transformed = preprocessor.transform(training.head(1))
        self.assertEqual(transformed["pickup"].iloc[0], "__missing__")
        self.assertEqual(transformed["delivery"].iloc[0], "__missing__")
        self.assertEqual(transformed["equipment"].iloc[0], "__missing__")

        labeled = pd.read_csv(ROOT / "train-test.csv", parse_dates=["date"])
        history = labeled.loc[labeled["date"].dt.month.le(8)]
        december = pd.read_csv(ROOT / "december-chart-inputs.csv", parse_dates=["date"])
        december_features = FreightPreprocessor().fit(history).transform(december)
        self.assertEqual(list(december_features.columns), list(FEATURE_COLUMNS))
        self.assertEqual(len(december_features), 31)
        self.assertTrue(december_features.select_dtypes(include="number").notna().all().all())

    def test_target_values_do_not_change_preprocessing(self) -> None:
        training = sample_frame()
        changed_target = training.copy()
        changed_target["posted_rate"] = [1e9, -1e9, 0]
        original = FreightPreprocessor().fit_transform(training)
        changed = FreightPreprocessor().fit_transform(changed_target)
        pd.testing.assert_frame_equal(original, changed)

    def test_chronological_split_counts(self) -> None:
        data = pd.read_csv(ROOT / "train-test.csv", parse_dates=["date"])
        training, development_validation, final_holdout = chronological_split(data)
        counts = {
            "training": len(training),
            "development_validation": len(development_validation),
            "final_holdout": len(final_holdout),
        }
        self.assertEqual(counts, EXPECTED_SPLIT_COUNTS)
        self.assertEqual(training["date"].max().month, 8)
        self.assertTrue(development_validation["date"].dt.month.eq(9).all())
        self.assertTrue(final_holdout["date"].dt.month.eq(10).all())

    def test_source_csvs_remain_unchanged(self) -> None:
        paths = [ROOT / name for name in ("train-test.csv", "validation.csv", "december-chart-inputs.csv")]
        before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        training = pd.read_csv(paths[0]).head(100)
        inference = pd.read_csv(paths[1]).head(20)
        preprocessor = FreightPreprocessor().fit(training)
        preprocessor.transform(inference)
        after = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        self.assertEqual(before, after)


class PsoTests(unittest.TestCase):
    def test_decoded_parameters_stay_within_bounds_and_depth_constraint(self) -> None:
        for position in (
            np.array([0.02, 15, 4, 15, 0]),
            np.array([0.12, 63, 10, 100, 10]),
            np.array([0.07, 63, 4, 51, 5]),
        ):
            parameters = decode_position(position)
            self.assertGreaterEqual(parameters["learning_rate"], DIMENSIONS["learning_rate"][0])
            self.assertLessEqual(parameters["learning_rate"], DIMENSIONS["learning_rate"][1])
            self.assertGreaterEqual(parameters["num_leaves"], DIMENSIONS["num_leaves"][0])
            self.assertLessEqual(parameters["num_leaves"], 2 ** parameters["max_depth"])
            self.assertGreaterEqual(parameters["min_child_samples"], DIMENSIONS["min_child_samples"][0])
            self.assertLessEqual(parameters["min_child_samples"], DIMENSIONS["min_child_samples"][1])
            self.assertGreaterEqual(parameters["reg_lambda"], DIMENSIONS["reg_lambda"][0])
            self.assertLessEqual(parameters["reg_lambda"], DIMENSIONS["reg_lambda"][1])

    def test_particle_swarm_caches_candidates_and_respects_budget(self) -> None:
        calls = []
        optimizer = ParticleSwarmOptimizer(
            [SearchDimension("constant", 1, 1)],
            particles=3,
            iterations=5,
            max_evaluations=2,
            seed=42,
            stall_patience=5,
        )
        result = optimizer.optimize(
            lambda parameters: calls.append(parameters["constant"]) or 1.0,
            lambda position: {"constant": int(round(position[0]))},
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(result.unique_evaluations, 1)
        self.assertLessEqual(result.unique_evaluations, 2)
        self.assertTrue(result.history["cache_hit"].any())

    def test_development_reader_stops_before_october(self) -> None:
        data = load_development_data()
        self.assertEqual(len(data), PSO_DEVELOPMENT_ROWS)
        self.assertEqual(data["date"].dt.month.max(), 9)
        self.assertTrue(data["date"].dt.month.le(9).all())

    def test_forward_fitness_windows_are_disjoint_and_ordered(self) -> None:
        folds = temporal_folds(load_development_data())
        self.assertEqual(folds["fit"]["date"].dt.month.max(), 5)
        self.assertTrue(folds["early_stop"]["date"].dt.month.eq(6).all())
        self.assertTrue(folds["fitness"]["date"].dt.month.isin([7, 8]).all())
        self.assertTrue(folds["september"]["date"].dt.month.eq(9).all())
        self.assertLess(folds["fit"]["date"].max(), folds["early_stop"]["date"].min())
        self.assertLess(folds["early_stop"]["date"].max(), folds["fitness"]["date"].min())
        self.assertLess(folds["fitness"]["date"].max(), folds["september"]["date"].min())

    def test_source_data_hashes_do_not_change(self) -> None:
        paths = [ROOT / "train-test.csv", ROOT / "validation.csv"]
        before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        load_development_data()
        after = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        self.assertEqual(before, after)


class HoldoutTests(unittest.TestCase):
    def test_lane_familiarity_uses_raw_lane_not_fallback_category(self) -> None:
        training = pd.DataFrame(
            {
                "pickup": ["Lexington", "Lexington"],
                "delivery": ["Fort Wayne", "Fort Wayne"],
                "distance": [360, 370],
                "equipment": ["Dry Van", "Dry Van"],
                "weight": [32000, 31000],
                "date": ["2025-08-01", "2025-08-02"],
            }
        )
        unseen = pd.DataFrame(
            {
                "pickup": ["New City"],
                "delivery": ["Other City"],
                "distance": [500],
                "equipment": ["Dry Van"],
                "weight": [30000],
                "date": ["2025-10-01"],
            }
        )
        train_lanes = set(build_features(training)["lane"].astype(str))
        raw_unseen_lane = build_features(unseen)["lane"].astype(str).iloc[0]
        transformed_lane = FreightPreprocessor().fit(training).transform(unseen)["lane"].astype(str).iloc[0]
        self.assertNotIn(raw_unseen_lane, train_lanes)
        self.assertIn(transformed_lane, train_lanes)

    def test_december_inputs_match_frozen_model_schema(self) -> None:
        december = pd.read_csv(ROOT / "december-chart-inputs.csv", parse_dates=["date"])
        metadata = json.loads((MODEL_DIR / "final_preprocessing.json").read_text(encoding="utf-8"))
        features = restore_preprocessor(metadata).transform(december)
        self.assertEqual(len(features), 31)
        self.assertEqual(list(features.columns), list(FEATURE_COLUMNS))
        self.assertTrue(np.isfinite(features.select_dtypes(include="number").to_numpy()).all())
        self.assertTrue(december["predicted_rate"].isna().all())

    def test_october_predictions_are_complete_aligned_and_valid(self) -> None:
        config = load_frozen_config()
        self.assertFalse(config["holdout"]["use_for_tuning_or_early_stopping"])
        october = pd.read_csv(
            ROOT / "train-test.csv",
            skiprows=range(1, DEVELOPMENT_ROWS + 1),
            nrows=HOLDOUT_ROWS,
        )
        predictions = pd.read_csv(ROOT / "phase5_results" / "october_predictions_internal.csv")
        self.assertEqual(len(predictions), HOLDOUT_ROWS)
        self.assertEqual(predictions["load_id"].tolist(), october["load_id"].tolist())
        self.assertFalse(predictions["load_id"].duplicated().any())
        columns = [column for column in predictions if column.endswith("_prediction")]
        values = predictions[columns].to_numpy(dtype=float)
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue((values > 0).all())


class SubmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.validation = pd.read_csv(ROOT / "validation.csv", dtype={"load_id": str})
        cls.template = pd.read_csv(ROOT / "validation-predictions-template.csv", dtype={"load_id": str})
        cls.predictions = pd.read_csv(PREDICTION_FILE, dtype={"load_id": str})
        cls.december_source = pd.read_csv(ROOT / "december-chart-inputs.csv")
        cls.december_output = pd.read_csv(DECEMBER_FILE)
        cls.metadata = json.loads((MODEL_DIR / "final_preprocessing.json").read_text(encoding="utf-8"))
        cls.integrity = json.loads((ROOT / "submission_integrity.json").read_text(encoding="utf-8"))

    def test_validation_schema_ids_and_rate_validity(self) -> None:
        self.assertEqual(list(self.predictions.columns), OUTPUT_COLUMNS)
        self.assertEqual(len(self.predictions), 12_000)
        self.assertFalse(self.predictions["load_id"].duplicated().any())
        self.assertEqual(self.predictions["load_id"].tolist(), self.template["load_id"].tolist())
        self.assertEqual(set(self.predictions["load_id"]), set(self.validation["load_id"]))
        values = self.predictions["predicted_rate"].to_numpy(dtype=float)
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue((values > 0).all())

    def test_december_schema_and_original_values(self) -> None:
        self.assertEqual(list(self.december_output.columns), DECEMBER_COLUMNS)
        self.assertEqual(len(self.december_output), 31)
        pd.testing.assert_frame_equal(
            self.december_source[DECEMBER_COLUMNS[:-1]],
            self.december_output[DECEMBER_COLUMNS[:-1]],
            check_dtype=False,
        )
        values = self.december_output["predicted_rate"].to_numpy(dtype=float)
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue((values > 0).all())

    def test_final_model_uses_approved_features_and_reloads(self) -> None:
        self.assertEqual(self.metadata["training_rows"], 48_000)
        self.assertEqual(self.metadata["features"], list(FEATURE_COLUMNS))
        self.assertFalse({"load_id", "posted_rate"}.intersection(self.metadata["features"]))
        self.assertFalse({"market_index", "quote_signal"}.intersection(self.metadata["features"]))
        preprocessor = restore_preprocessor(self.metadata)
        model = lgb.Booster(model_file=str(MODEL_DIR / "final_pso_lightgbm.txt"))
        features = preprocessor.transform(self.validation.head(200))
        self.assertEqual(list(features.columns), list(FEATURE_COLUMNS))
        for column in CATEGORICAL_FEATURES:
            self.assertIsInstance(features[column].dtype, pd.CategoricalDtype)
        actual = model.predict(features)
        saved = self.predictions.set_index("load_id").loc[
            self.validation.head(200)["load_id"], "predicted_rate"
        ]
        np.testing.assert_allclose(actual, saved.to_numpy(), rtol=0, atol=1e-10)

    def test_integrity_report_and_original_files(self) -> None:
        self.assertTrue(all(self.integrity["checks"].values()))
        before_after = self.integrity["source_sha256_before_and_after"]
        self.assertEqual(before_after["before"], before_after["after"])
        self.assertEqual(source_hashes(), before_after["after"])
        chart = ROOT / "scorer_results" / "candidate_december.png"
        self.assertTrue(chart.is_file())
        self.assertGreater(chart.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()