from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ("pickup", "delivery", "distance", "equipment", "weight", "date")
NUMERIC_FEATURES = (
    "distance",
    "weight",
    "weight_missing",
    "weight_invalid",
    "month",
    "day_of_week",
    "week_of_year",
)
CATEGORICAL_FEATURES = ("pickup", "delivery", "equipment", "lane")
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
MISSING_CATEGORY = "__missing__"


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    missing_columns = set(REQUIRED_COLUMNS) - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Missing required input columns: {sorted(missing_columns)}")

    features = pd.DataFrame(index=frame.index)
    distance = pd.to_numeric(frame["distance"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    weight = pd.to_numeric(frame["weight"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    features["distance"] = distance.astype(float)
    features["weight_missing"] = weight.isna().astype(float)
    features["weight_invalid"] = (weight.notna() & weight.le(0)).astype(float)
    features["weight"] = weight.mask(weight.le(0)).astype(float)

    dates = pd.to_datetime(frame["date"], errors="coerce")
    features["month"] = dates.dt.month.astype(float)
    features["day_of_week"] = dates.dt.dayofweek.astype(float)
    features["week_of_year"] = dates.dt.isocalendar().week.astype(float)

    for column in ("pickup", "delivery", "equipment"):
        values = frame[column].astype("string").str.strip()
        features[column] = values.mask(values.eq(""), pd.NA).fillna(MISSING_CATEGORY).astype(str)

    features["lane"] = features["pickup"] + " -> " + features["delivery"]
    return features.loc[:, FEATURE_COLUMNS]


class FreightPreprocessor:
    def __init__(self) -> None:
        self.numeric_medians_: dict[str, float] = {}
        self.categories_: dict[str, tuple[str, ...]] = {}
        self.fallback_categories_: dict[str, str] = {}

    def fit(self, frame: pd.DataFrame) -> FreightPreprocessor:
        features = build_features(frame)
        self.numeric_medians_ = {
            column: float(features[column].median())
            if features[column].notna().any()
            else 0.0
            for column in NUMERIC_FEATURES
        }
        self.categories_ = {}
        self.fallback_categories_ = {}
        for column in CATEGORICAL_FEATURES:
            observed = features[column].astype(str)
            self.categories_[column] = tuple(sorted(set(observed)))
            self.fallback_categories_[column] = str(observed.mode().iloc[0])
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not self.numeric_medians_ or not self.categories_:
            raise RuntimeError("Call fit with training records before transform.")

        features = build_features(frame)
        for column, median in self.numeric_medians_.items():
            values = pd.to_numeric(features[column], errors="coerce")
            features[column] = values.replace([np.inf, -np.inf], np.nan).fillna(median).astype(float)

        for column, categories in self.categories_.items():
            values = features[column].astype("string")
            values = values.where(values.isin(categories), self.fallback_categories_[column])
            features[column] = pd.Categorical(values, categories=categories)

        return features.loc[:, FEATURE_COLUMNS]

    def fit_transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.fit(frame).transform(frame)