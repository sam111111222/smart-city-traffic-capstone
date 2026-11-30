"""
data_prep.py - Build the modelling dataset for Part 3.

Steps
-----
1. Load, validate and clean the raw CSV (cleaning.py, reused from Part 2)
2. Engineer features (feature_engineering.py, reused from Part 2)
3. Add the brief's congestion_category (quartiles of traffic_volume)
4. Add the PROXY accident-risk label `high_risk`
5. Split chronologically: train = before 2018, test = 2018

IMPORTANT: no real accident data exists for this dataset. `high_risk` is a
documented PROXY (High/Severe congestion together with severe or
low-visibility weather). It demonstrates the classification workflow only and
must not be read as a prediction of real accidents.
"""

import logging

import numpy as np
import pandas as pd

from src import config
from src.cleaning import clean_data, load_raw_data, save_data, validate_schema
from src.feature_engineering import engineer_features

logger = logging.getLogger(__name__)


def add_congestion_category(df: pd.DataFrame) -> pd.DataFrame:
    """Congestion category from the quartiles of traffic_volume (code given in the brief)."""
    df = df.copy()
    q1, q2, q3 = df["traffic_volume"].quantile([0.25, 0.5, 0.75]).values
    logger.debug("Congestion quartiles: Q1 = %.1f, Q2 = %.1f, Q3 = %.1f", q1, q2, q3)

    def bucket(v):
        if v <= q1:
            return "Low"
        elif v <= q2:
            return "Medium"
        elif v <= q3:
            return "High"
        return "Severe"

    df["congestion_category"] = df["traffic_volume"].apply(bucket)
    counts = df["congestion_category"].value_counts().reindex(config.CONGESTION_ORDER)
    logger.info("Added congestion_category (quartile based): %s", counts.to_dict())
    return df


def add_proxy_risk_label(df: pd.DataFrame) -> pd.DataFrame:
    """Proxy accident-risk label (brief's definition).

    High risk = High/Severe congestion AND (severe weather OR low visibility).
    Severe weather is defined here as Snow, Thunderstorm or Squall.
    """
    df = df.copy()
    high_congestion = df["congestion_category"].isin(["High", "Severe"])
    risky_weather = (df["weather_main"].isin(config.SEVERE_WEATHER)
                     | (df["is_low_visibility"] == 1))
    df["high_risk"] = (high_congestion & risky_weather).astype(int)
    logger.info("Added PROXY label high_risk: %d of %d hours (%.1f%%) flagged high risk "
                "(severe weather = %s, or low visibility)", int(df["high_risk"].sum()), len(df),
                100 * df["high_risk"].mean(), sorted(config.SEVERE_WEATHER))
    return df


def add_weather_severity(df: pd.DataFrame) -> pd.DataFrame:
    """Ordinal weather severity score (0 = benign ... 3 = severe), used for clustering."""
    df = df.copy()
    severity = {"Clear": 0, "Clouds": 0,
                "Drizzle": 1, "Haze": 1, "Mist": 1, "Smoke": 1,
                "Rain": 2, "Fog": 2,
                "Snow": 3, "Thunderstorm": 3, "Squall": 3}
    df["weather_severity"] = df["weather_main"].map(severity).fillna(1).astype(int)
    return df


def ensure_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Make sure every weather_* one-hot column exists (missing types get zeros)."""
    df = df.copy()
    for col in config.FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = 0
            logger.warning("Feature '%s' missing from data; filled with 0", col)
    return df


def build_dataset(save: bool = True) -> pd.DataFrame:
    """Run the full preparation and (optionally) save model_dataset.csv."""
    df = load_raw_data(config.RAW_DATA)
    validate_schema(df)
    df = clean_data(df)
    df = engineer_features(df)
    df = add_congestion_category(df)
    df = add_proxy_risk_label(df)
    df = add_weather_severity(df)
    df = ensure_feature_columns(df)
    if save:
        save_data(df, config.MODEL_DATASET)
    return df


def load_dataset() -> pd.DataFrame:
    """Load the prepared dataset, building it first if it does not exist yet."""
    if not config.MODEL_DATASET.exists():
        logger.info("Prepared dataset not found; building it now")
        return build_dataset(save=True)
    df = pd.read_csv(config.MODEL_DATASET, parse_dates=["date_time"])
    logger.info("Loaded prepared dataset: %d rows, %d columns", df.shape[0], df.shape[1])
    return df


def train_test_split_by_time(df: pd.DataFrame):
    """Chronological split: the model is tested on a later period it has never seen."""
    cutoff = pd.Timestamp(config.TEST_START)
    train = df[df["date_time"] < cutoff].copy()
    test = df[df["date_time"] >= cutoff].copy()
    logger.info("Chronological split at %s: train = %d rows (%s to %s), test = %d rows (%s to %s)",
                config.TEST_START, len(train), train["date_time"].min().date(),
                train["date_time"].max().date(), len(test), test["date_time"].min().date(),
                test["date_time"].max().date())
    return train, test


def make_feature_row(when: pd.Timestamp, weather_main: str, temp_c: float,
                     rain_1h: float = 0.0, snow_1h: float = 0.0, clouds_all: float = 50.0,
                     is_holiday: int = 0) -> pd.DataFrame:
    """Build one model-ready row from simple inputs (used by the API and recommender)."""
    hour, dow, month = when.hour, when.dayofweek, when.month
    is_weekend = int(dow >= 5)
    row = {
        "hour": hour, "day_of_week": dow, "month": month, "is_weekend": is_weekend,
        "is_rush_hour": int(hour in {6, 7, 8, 15, 16, 17} and not is_weekend and not is_holiday),
        "is_holiday": int(is_holiday),
        "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
        "day_of_week_sin": np.sin(2 * np.pi * dow / 7), "day_of_week_cos": np.cos(2 * np.pi * dow / 7),
        "month_sin": np.sin(2 * np.pi * (month - 1) / 12),
        "month_cos": np.cos(2 * np.pi * (month - 1) / 12),
        "temp_c": temp_c, "rain_1h": rain_1h, "snow_1h": snow_1h, "clouds_all": clouds_all,
        "has_rain": int(rain_1h > 0), "has_snow": int(snow_1h > 0),
        "is_precipitation": int(weather_main in {"Rain", "Drizzle", "Snow", "Thunderstorm", "Squall"}),
        "is_low_visibility": int(weather_main in {"Fog", "Mist", "Haze", "Smoke"}),
        "is_freezing": int(temp_c <= 0),
    }
    for w in config.WEATHER_TYPES:
        row[f"weather_{w}"] = int(weather_main == w)
    return pd.DataFrame([row])[config.FEATURE_COLUMNS]
