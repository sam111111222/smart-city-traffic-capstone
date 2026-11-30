"""
config.py - Shared paths, constants and the logging setup for Part 3.

setup_logging() is only CALLED by entry-point scripts (run_all.py, recommend.py,
api.py, api_demo.py). Library modules only use logging.getLogger(__name__).
"""

import logging
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA = PROJECT_DIR / "data" / "raw" / "Metro_Interstate_Traffic_Volume.csv"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
MODEL_DATASET = PROCESSED_DIR / "model_dataset.csv"
MODELS_DIR = PROJECT_DIR / "models"
REGISTRY_FILE = MODELS_DIR / "model_registry.json"
OUTPUTS_DIR = PROJECT_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
LOGS_DIR = PROJECT_DIR / "logs"
MLFLOW_DB = PROJECT_DIR / "mlflow.db"
MLFLOW_ARTIFACTS = PROJECT_DIR / "mlruns"

# ---------------------------------------------------------------------------
# Modelling constants
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_START = "2018-01-01"            # chronological split: train before, test from here
SEVERE_WEATHER = {"Snow", "Thunderstorm", "Squall"}
CONGESTION_ORDER = ["Low", "Medium", "High", "Severe"]

# Common feature set used by every supervised model (Task 1 requirement)
TIME_FEATURES = ["hour", "day_of_week", "month", "is_weekend", "is_rush_hour"]
HOLIDAY_FEATURES = ["is_holiday"]
CYCLICAL_FEATURES = ["hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos",
                     "month_sin", "month_cos"]
WEATHER_NUMERIC = ["temp_c", "rain_1h", "snow_1h", "clouds_all"]
WEATHER_FLAGS = ["has_rain", "has_snow", "is_precipitation", "is_low_visibility", "is_freezing"]
WEATHER_TYPES = ["Clear", "Clouds", "Drizzle", "Fog", "Haze", "Mist", "Rain", "Smoke",
                 "Snow", "Squall", "Thunderstorm"]
WEATHER_ONEHOT = [f"weather_{w}" for w in WEATHER_TYPES]

FEATURE_COLUMNS = (TIME_FEATURES + HOLIDAY_FEATURES + CYCLICAL_FEATURES
                   + WEATHER_NUMERIC + WEATHER_FLAGS + WEATHER_ONEHOT)


# ---------------------------------------------------------------------------
# Logging (entry points only)
# ---------------------------------------------------------------------------
def setup_logging(log_name: str, debug: bool = False) -> Path:
    """Log to the console and to logs/<log_name>.log.

    Format: timestamp | level | module | message
    """
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOGS_DIR / f"{log_name}.log"
    formatter = logging.Formatter("%(asctime)s | %(levelname)-8s | %(module)s | %(message)s",
                                  datefmt="%Y-%m-%d %H:%M:%S")

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG if debug else logging.INFO)
    root.handlers.clear()
    root.addHandler(console)
    root.addHandler(file_handler)

    # Keep noisy third-party libraries quiet
    for noisy in ("matplotlib", "PIL", "mlflow", "alembic", "urllib3", "git", "werkzeug",
                  "shap", "numba", "sqlalchemy"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return log_file
