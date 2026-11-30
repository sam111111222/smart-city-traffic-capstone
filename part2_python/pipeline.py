"""
pipeline.py - Task 1: Data pipeline for the Metro Interstate Traffic Volume dataset.

Stages
------
1. Load the raw CSV (with exception handling for file and parsing errors)
2. Validate the schema (all expected columns present) BEFORE any processing
3. Clean the data, one logged step at a time:
   a. Standardise inconsistent categorical values
   b. Parse and validate the date_time field
   c. Convert numeric columns and drop rows that cannot be used
   d. Remove exact duplicate rows
   e. Resolve duplicate timestamps (one row per hour)
   f. Detect impossible values (0 K temperatures, implausible rainfall)
      and impute them with the MONTHLY median (loop over months)
4. Save the cleaned dataset to data/processed/traffic_clean.csv
5. Engineer features (feature_engineering.py) and save traffic_features.csv
6. Create and save figures (visualizations.py) in figures/

This file is the project's entry point: it is the only place where logging
handlers are configured. Other modules only call logging.getLogger(__name__).

Usage
-----
    python pipeline.py                 # normal run (INFO and above)
    python pipeline.py --debug         # also show DEBUG values (e.g. monthly medians)
    python pipeline.py --input path/to/file.csv
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from feature_engineering import engineer_features
from visualizations import create_all_figures

# ---------------------------------------------------------------------------
# Logger for this module (never use the root logger directly)
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Project paths and constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR / "data" / "raw" / "Metro_Interstate_Traffic_Volume.csv"
DEFAULT_OUTPUT = BASE_DIR / "data" / "processed" / "traffic_clean.csv"
FEATURES_OUTPUT = BASE_DIR / "data" / "processed" / "traffic_features.csv"
LOG_FILE = BASE_DIR / "pipeline.log"
FIGURES_DIR = BASE_DIR / "figures"

EXPECTED_COLUMNS = [
    "holiday", "temp", "rain_1h", "snow_1h", "clouds_all",
    "weather_main", "weather_description", "date_time", "traffic_volume",
]
NUMERIC_COLUMNS = ["temp", "rain_1h", "snow_1h", "clouds_all", "traffic_volume"]
CATEGORICAL_COLUMNS = ["holiday", "weather_main", "weather_description"]
DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"

# Physically plausible ranges (anything outside is treated as a sensor error)
TEMP_MIN_K, TEMP_MAX_K = 220.0, 330.0   # about -53 C to +57 C
RAIN_MAX_MM = 300.0                      # world-record hourly rainfall is ~305 mm
CLOUDS_MIN, CLOUDS_MAX = 0, 100          # percentage cloud cover


class SchemaValidationError(ValueError):
    """Raised when the input file does not have the expected columns."""


class DataLoadError(Exception):
    """Raised when the raw input file cannot be read."""


class DataSaveError(Exception):
    """Raised when an output file cannot be written."""


# ---------------------------------------------------------------------------
# Logging configuration (entry point only)
# ---------------------------------------------------------------------------
def setup_logging(debug: bool = False, log_file: Path = LOG_FILE) -> None:
    """Send log messages to both the console and a log file.

    Format: timestamp | level | module | message
    DEBUG messages only appear when debug=True.
    """
    level = logging.DEBUG if debug else logging.INFO
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(module)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)

    # Configure the top-level logger once; module loggers pass messages up to it.
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()
    root.addHandler(console_handler)
    root.addHandler(file_handler)

    # Keep third-party libraries quiet
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Stage 1: Load
# ---------------------------------------------------------------------------
def load_raw_data(path: Path) -> pd.DataFrame:
    """Load the raw CSV. Raises a clear error if the file cannot be read."""
    logger.info("Loading raw data from %s", path)
    try:
        # keep_default_na=False stops pandas turning the text 'None' into NaN
        df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    except FileNotFoundError as error:
        logger.error("Input file not found: %s", path, exc_info=True)
        raise DataLoadError(path) from error
    except PermissionError as error:
        logger.error("No permission to read input file (is it open in another program?): %s",
                     path, exc_info=True)
        raise DataLoadError(path) from error
    except pd.errors.EmptyDataError as error:
        logger.error("Input file is empty: %s", path, exc_info=True)
        raise DataLoadError(path) from error
    except pd.errors.ParserError as error:
        logger.error("Input file is not a valid CSV: %s", path, exc_info=True)
        raise DataLoadError(path) from error

    logger.info("Raw data loaded successfully: %d rows, %d columns", df.shape[0], df.shape[1])
    return df


# ---------------------------------------------------------------------------
# Stage 2: Validate schema
# ---------------------------------------------------------------------------
def validate_schema(df: pd.DataFrame) -> None:
    """Check that every expected column is present before any processing."""
    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    extra = [col for col in df.columns if col not in EXPECTED_COLUMNS]

    if missing:
        raise SchemaValidationError(f"Missing expected columns: {missing}")
    if extra:
        logger.warning("Schema check: %d unexpected column(s) found and ignored: %s",
                       len(extra), extra)
    logger.info("Schema validated: all %d expected columns present", len(EXPECTED_COLUMNS))


# ---------------------------------------------------------------------------
# Stage 3: Cleaning steps (each one logs separately)
# ---------------------------------------------------------------------------
def standardise_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Fix inconsistent text values, e.g. 'Sky is Clear' vs 'sky is clear', 'SQUALLS'."""
    df = df.copy()
    rules = {
        "holiday": lambda s: s.str.strip(),
        "weather_main": lambda s: s.str.strip().str.title(),
        "weather_description": lambda s: s.str.strip().str.lower(),
    }
    for col in CATEGORICAL_COLUMNS:
        before = df[col].astype("string")
        after = rules[col](before.fillna("None"))
        changed = int((before.fillna("None") != after).sum()) + int(before.isna().sum())
        df[col] = after
        if changed > 0:
            logger.warning("Standardised %d value(s) in '%s' (reason: inconsistent case, "
                           "spacing or missing text)", changed, col)
        else:
            logger.info("Checked '%s': all values already consistent", col)
    logger.info("Categorical values: %d weather types, %d weather descriptions",
                df["weather_main"].nunique(), df["weather_description"].nunique())
    return df


def parse_datetimes(df: pd.DataFrame) -> pd.DataFrame:
    """Convert date_time text to real datetimes and drop rows that cannot be parsed."""
    df = df.copy()
    df["date_time"] = pd.to_datetime(df["date_time"], format=DATETIME_FORMAT, errors="coerce")
    bad = int(df["date_time"].isna().sum())
    if bad > 0:
        df = df.dropna(subset=["date_time"])
        logger.warning("Dropped %d row(s) with an invalid or missing date_time "
                       "(reason: could not parse as %s)", bad, DATETIME_FORMAT)
    else:
        logger.info("Parsed date_time for all rows")
    logger.info("Date range: %s to %s", df["date_time"].min(), df["date_time"].max())
    return df


def convert_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Make sure numeric columns are numbers; drop rows with no usable traffic_volume."""
    df = df.copy()
    for col in NUMERIC_COLUMNS:
        original_missing = df[col].isna().sum()
        df[col] = pd.to_numeric(df[col], errors="coerce")
        newly_missing = int(df[col].isna().sum() - original_missing)
        if newly_missing > 0:
            logger.warning("Converted %d non-numeric value(s) in '%s' to missing "
                           "(reason: text in a numeric column)", newly_missing, col)

    bad_target = df["traffic_volume"].isna() | (df["traffic_volume"] < 0)
    if bad_target.any():
        n = int(bad_target.sum())
        df = df[~bad_target]
        logger.warning("Dropped %d row(s) with missing or negative traffic_volume "
                       "(reason: target value unusable)", n)
    else:
        logger.info("Numeric columns validated: no missing or negative traffic_volume")
    df["traffic_volume"] = df["traffic_volume"].astype(int)
    return df


def remove_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that are identical in every column."""
    n_dupes = int(df.duplicated().sum())
    if n_dupes > 0:
        df = df.drop_duplicates()
        logger.warning("Dropped %d exact duplicate row(s) (reason: identical in every column)",
                       n_dupes)
    else:
        logger.info("No exact duplicate rows found")
    return df


def resolve_duplicate_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per hour.

    The raw data repeats an hour once for each weather condition recorded in it
    (e.g. Rain + Mist + Fog). traffic_volume is identical on those rows, so keeping
    them would count that hour's traffic several times. We keep the first record.
    """
    dup_mask = df.duplicated(subset="date_time", keep="first")
    n_dupes = int(dup_mask.sum())
    if n_dupes > 0:
        n_hours = int(df.loc[dup_mask, "date_time"].nunique())
        df = df[~dup_mask]
        logger.warning("Dropped %d row(s) sharing a timestamp with another row across %d hour(s) "
                       "(reason: several weather records for the same hour; kept the first)",
                       n_dupes, n_hours)
    else:
        logger.info("No duplicate timestamps found")
    return df


def impute_with_monthly_median(df: pd.DataFrame, column: str, invalid_mask: pd.Series,
                               reason: str) -> pd.DataFrame:
    """Replace invalid values in `column` with the median of the SAME month.

    Loops over each year-month explicitly, so a January error gets a January
    median rather than a single global average. Falls back to the calendar-month
    median (all years) if that year-month has no valid values.
    """
    df = df.copy()
    n_invalid = int(invalid_mask.sum())
    if n_invalid == 0:
        logger.info("Checked '%s': no impossible values found", column)
        return df

    year_month = df["date_time"].dt.to_period("M")
    calendar_month = df["date_time"].dt.month
    valid = ~invalid_mask

    for period in sorted(year_month[invalid_mask].unique()):
        rows_to_fix = invalid_mask & (year_month == period)
        donor_values = df.loc[valid & (year_month == period), column]

        if donor_values.empty:
            donor_values = df.loc[valid & (calendar_month == period.month), column]
            logger.debug("No valid '%s' values in %s; using calendar-month median instead",
                         column, period)

        median_value = float(donor_values.median())
        df.loc[rows_to_fix, column] = median_value
        logger.debug("Monthly median for '%s' in %s = %.2f (applied to %d row(s))",
                     column, period, median_value, int(rows_to_fix.sum()))

    logger.warning("Imputed %d value(s) in '%s' with the monthly median (reason: %s)",
                   n_invalid, column, reason)
    return df


def handle_impossible_values(df: pd.DataFrame) -> pd.DataFrame:
    """Detect physically impossible readings and fix them one column at a time."""
    # Temperature: 0 K (absolute zero) or outside a plausible weather range
    temp_invalid = (df["temp"] < TEMP_MIN_K) | (df["temp"] > TEMP_MAX_K) | df["temp"].isna()
    df = impute_with_monthly_median(
        df, "temp", temp_invalid,
        f"temperature outside plausible range {TEMP_MIN_K}-{TEMP_MAX_K} K (e.g. 0 K sensor error)")

    # Rainfall: negative or above the world-record hourly rainfall
    rain_invalid = (df["rain_1h"] < 0) | (df["rain_1h"] > RAIN_MAX_MM) | df["rain_1h"].isna()
    df = impute_with_monthly_median(
        df, "rain_1h", rain_invalid,
        f"rainfall outside plausible range 0-{RAIN_MAX_MM} mm per hour")

    # Snowfall: cannot be negative
    snow_invalid = (df["snow_1h"] < 0) | df["snow_1h"].isna()
    df = impute_with_monthly_median(df, "snow_1h", snow_invalid, "negative or missing snowfall")

    # Cloud cover is a percentage: clip to 0-100
    clouds_invalid = (df["clouds_all"] < CLOUDS_MIN) | (df["clouds_all"] > CLOUDS_MAX)
    if clouds_invalid.any():
        df = df.copy()
        df["clouds_all"] = df["clouds_all"].clip(CLOUDS_MIN, CLOUDS_MAX)
        logger.warning("Capped %d 'clouds_all' value(s) to the 0-100 range "
                       "(reason: percentage out of range)", int(clouds_invalid.sum()))
    else:
        logger.info("Checked 'clouds_all': all values within 0-100")

    # Near-zero traffic is kept (it is a real measurement) but flagged for awareness
    low_traffic = int((df["traffic_volume"] < 100).sum())
    logger.info("Found %d hour(s) with traffic_volume below 100 (kept; likely closures "
                "or sensor outages)", low_traffic)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Run every cleaning step in order."""
    start_rows = len(df)
    df = standardise_categoricals(df)
    df = parse_datetimes(df)
    df = convert_numeric_columns(df)
    df = remove_exact_duplicates(df)
    df = resolve_duplicate_timestamps(df)
    df = handle_impossible_values(df)
    df = df.sort_values("date_time").reset_index(drop=True)
    logger.info("Cleaning finished: %d rows in, %d rows out (%d removed)",
                start_rows, len(df), start_rows - len(df))
    return df


# ---------------------------------------------------------------------------
# Stage 4: Save
# ---------------------------------------------------------------------------
def save_data(df: pd.DataFrame, path: Path) -> None:
    """Write a DataFrame to CSV, creating the folder if needed."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    except PermissionError as error:
        logger.error("Cannot write %s: permission denied. Close the file if it is open "
                     "in Excel or another program, then run the pipeline again.", path)
        raise DataSaveError(path) from error
    except OSError as error:
        logger.error("Cannot write %s", path, exc_info=True)
        raise DataSaveError(path) from error
    logger.info("Saved %d rows, %d columns to %s", df.shape[0], df.shape[1], path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean the Metro Interstate Traffic Volume data.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Raw CSV file")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Cleaned CSV file")
    parser.add_argument("--debug", action="store_true", help="Show DEBUG-level messages")
    return parser.parse_args()


def run_pipeline(input_path: Path, output_path: Path) -> pd.DataFrame:
    df = load_raw_data(input_path)
    validate_schema(df)
    df = clean_data(df)
    save_data(df, output_path)

    features = engineer_features(df)
    save_data(features, FEATURES_OUTPUT)

    create_all_figures(features, FIGURES_DIR)
    return features


def main() -> int:
    args = parse_args()
    setup_logging(debug=args.debug)
    logger.info("=== Traffic pipeline started ===")
    try:
        run_pipeline(args.input, args.output)
    except DataLoadError:
        # Details already logged inside load_raw_data
        logger.error("Pipeline stopped: the raw data could not be loaded")
        return 1
    except DataSaveError:
        # Details already logged inside save_data
        logger.error("Pipeline stopped: an output file could not be saved")
        return 1
    except SchemaValidationError:
        logger.error("Pipeline stopped: schema validation failed", exc_info=True)
        return 1
    except Exception:  # last-resort safety net so the user never sees a raw crash
        logger.error("Pipeline stopped: unexpected error", exc_info=True)
        return 1

    logger.info("=== Traffic pipeline finished successfully ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
