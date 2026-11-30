"""
feature_engineering.py - Task 2: Create ML-ready features from the cleaned data.

Features created
----------------
Time       : hour, day_of_week, day_name, month, year, is_weekend, is_holiday,
             is_rush_hour, and cyclical encodings (hour, day of week, month)
Weather    : temp_c, one-hot weather_main columns, has_rain, has_snow,
             is_precipitation, is_low_visibility, is_freezing
Numerical  : temp_c_scaled (z-score), clouds_scaled (min-max),
             rain_log_scaled (log1p then min-max)
Target     : congestion_level (data-driven, quartile based) + congestion_code,
             and is_congested (Part 1 definition: traffic_volume > 5,500)

Congestion target logic (data-driven)
-------------------------------------
The quartiles (25th, 50th, 75th percentiles) of traffic_volume are calculated
from the cleaned data and used as cut-off points:
    Low        : volume <  Q1
    Moderate   : Q1 <= volume < Q2 (median)
    High       : Q2 <= volume < Q3
    Very High  : volume >= Q3
Because the cut-offs come from the data itself, each level holds about a quarter
of all hours, which gives a balanced target for machine learning in Part 3.

This module does not configure logging; it only uses logging.getLogger(__name__).
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

KELVIN_OFFSET = 273.15
PART1_CONGESTION_THRESHOLD = 5500          # vehicles per hour (Part 1 definition)
RUSH_HOURS = {6, 7, 8, 15, 16, 17}         # weekday peaks found in Part 1
PRECIPITATION_TYPES = {"Rain", "Drizzle", "Snow", "Thunderstorm", "Squall"}
LOW_VISIBILITY_TYPES = {"Fog", "Mist", "Haze", "Smoke"}
CONGESTION_LABELS = ["Low", "Moderate", "High", "Very High"]


# ---------------------------------------------------------------------------
# Time features
# ---------------------------------------------------------------------------
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Hour, day, month, weekend, holiday and rush-hour indicators."""
    df = df.copy()
    dt = df["date_time"]
    df["hour"] = dt.dt.hour
    df["day_of_week"] = dt.dt.dayofweek            # 0 = Monday ... 6 = Sunday
    df["day_name"] = dt.dt.day_name()
    df["month"] = dt.dt.month
    df["year"] = dt.dt.year
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # The raw holiday column only labels the midnight row of a holiday.
    # Spread the label to every hour of that date, one holiday date at a time.
    df["is_holiday"] = 0
    holiday_dates = df.loc[df["holiday"] != "None", "date_time"].dt.normalize().unique()
    for holiday_date in holiday_dates:
        same_day = df["date_time"].dt.normalize() == holiday_date
        df.loc[same_day, "is_holiday"] = 1
    logger.debug("Holiday label spread from %d midnight rows to %d hourly rows",
                 len(holiday_dates), int(df["is_holiday"].sum()))

    # Weekday rush hour (not a weekend and not a holiday)
    df["is_rush_hour"] = (df["hour"].isin(RUSH_HOURS)
                          & (df["is_weekend"] == 0)
                          & (df["is_holiday"] == 0)).astype(int)
    logger.info("Added time features: hour, day_of_week, day_name, month, year, "
                "is_weekend, is_holiday, is_rush_hour")
    return df


def add_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode repeating time values on a circle so 23:00 sits next to 00:00."""
    df = df.copy()
    cycles = {"hour": 24, "day_of_week": 7, "month": 12}
    for column, period in cycles.items():
        # month runs 1-12, so shift it to 0-11 before encoding
        values = df[column] - 1 if column == "month" else df[column]
        angle = 2 * np.pi * values / period
        df[f"{column}_sin"] = np.sin(angle)
        df[f"{column}_cos"] = np.cos(angle)
        logger.debug("Cyclical encoding for '%s' uses period %d", column, period)
    logger.info("Added cyclical encodings: hour, day_of_week and month (sin/cos)")
    return df


# ---------------------------------------------------------------------------
# Weather features
# ---------------------------------------------------------------------------
def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """Temperature in Celsius, one-hot weather types and derived indicators."""
    df = df.copy()
    df["temp_c"] = df["temp"] - KELVIN_OFFSET

    weather_dummies = pd.get_dummies(df["weather_main"], prefix="weather", dtype=int)
    df = pd.concat([df, weather_dummies], axis=1)
    logger.debug("One-hot encoded weather_main into %d columns: %s",
                 weather_dummies.shape[1], list(weather_dummies.columns))

    df["has_rain"] = (df["rain_1h"] > 0).astype(int)
    df["has_snow"] = (df["snow_1h"] > 0).astype(int)
    df["is_precipitation"] = df["weather_main"].isin(PRECIPITATION_TYPES).astype(int)
    df["is_low_visibility"] = df["weather_main"].isin(LOW_VISIBILITY_TYPES).astype(int)
    df["is_freezing"] = (df["temp_c"] <= 0).astype(int)
    logger.info("Added weather features: temp_c, %d weather_* columns, has_rain, has_snow, "
                "is_precipitation, is_low_visibility, is_freezing", weather_dummies.shape[1])
    return df


# ---------------------------------------------------------------------------
# Scaled numerical features
# ---------------------------------------------------------------------------
def add_scaled_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create scaled versions of continuous variables using NumPy."""
    df = df.copy()

    # 1. Z-score: (x - mean) / standard deviation
    temp_values = df["temp_c"].to_numpy(dtype=float)
    temp_mean, temp_std = np.mean(temp_values), np.std(temp_values)
    df["temp_c_scaled"] = (temp_values - temp_mean) / temp_std
    logger.debug("temp_c z-score: mean = %.3f, std = %.3f", temp_mean, temp_std)

    # 2. Min-max: (x - min) / (max - min), range 0-1
    clouds = df["clouds_all"].to_numpy(dtype=float)
    c_min, c_max = np.min(clouds), np.max(clouds)
    df["clouds_scaled"] = (clouds - c_min) / (c_max - c_min)
    logger.debug("clouds_all min-max: min = %.1f, max = %.1f", c_min, c_max)

    # 3. Rainfall is very skewed (mostly 0), so log-transform first, then min-max
    rain_log = np.log1p(df["rain_1h"].to_numpy(dtype=float))
    r_min, r_max = np.min(rain_log), np.max(rain_log)
    df["rain_log_scaled"] = (rain_log - r_min) / (r_max - r_min) if r_max > r_min else 0.0
    logger.debug("rain_1h log1p min-max: min = %.3f, max = %.3f", r_min, r_max)

    logger.info("Added scaled features: temp_c_scaled (z-score), clouds_scaled (min-max), "
                "rain_log_scaled (log + min-max)")
    return df


# ---------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------
def add_congestion_target(df: pd.DataFrame) -> pd.DataFrame:
    """Data-driven congestion level from traffic_volume quartiles (see module docstring)."""
    df = df.copy()
    q1, q2, q3 = np.percentile(df["traffic_volume"], [25, 50, 75])
    logger.debug("Congestion thresholds from traffic_volume quartiles: "
                 "Q1 = %.0f, Q2 (median) = %.0f, Q3 = %.0f", q1, q2, q3)

    bins = [-np.inf, q1, q2, q3, np.inf]
    df["congestion_level"] = pd.cut(df["traffic_volume"], bins=bins,
                                    labels=CONGESTION_LABELS, right=False)
    df["congestion_code"] = df["congestion_level"].cat.codes      # 0 = Low ... 3 = Very High
    df["is_congested"] = (df["traffic_volume"] > PART1_CONGESTION_THRESHOLD).astype(int)

    counts = df["congestion_level"].value_counts().reindex(CONGESTION_LABELS)
    logger.info("Added congestion target: congestion_level counts %s; is_congested "
                "(> %d vehicles) = %d hours", counts.to_dict(),
                PART1_CONGESTION_THRESHOLD, int(df["is_congested"].sum()))
    return df


# ---------------------------------------------------------------------------
# Main function called by pipeline.py
# ---------------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run all feature steps and log the dataset shape before and after."""
    logger.info("Feature engineering started: dataset shape before = %d rows x %d columns",
                df.shape[0], df.shape[1])
    df = add_time_features(df)
    df = add_cyclical_features(df)
    df = add_weather_features(df)
    df = add_scaled_features(df)
    df = add_congestion_target(df)
    logger.info("Feature engineering finished: dataset shape after = %d rows x %d columns",
                df.shape[0], df.shape[1])
    return df
