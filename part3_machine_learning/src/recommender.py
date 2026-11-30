"""
recommender.py - Task 5: Travel-time recommendation system.

The dataset covers ONE road corridor (westbound I-94), so the system recommends
WHEN to travel rather than which route to take.

How a recommendation is made
----------------------------
1. Build a scenario for every hour in the user's travel window, using the
   chosen day (or "weekday"/"weekend"), month and weather. Typical temperature,
   rain, snow and cloud values for that month and weather come from history.
2. Predict traffic volume for each hour with the PRODUCTION regression model
   (chosen automatically from models/model_registry.json).
3. Look up how often each hour was historically congested (> 5,500 vehicles)
   for the same day type (and weather group when there is enough data).
4. Slide a window of the requested length across the hours, pick the window
   with the lowest predicted volume, and identify the busiest window to avoid.
5. Turn the result into a plain-language recommendation.
"""

import logging

import joblib
import numpy as np
import pandas as pd

from src import config, tracking
from src.data_prep import make_feature_row
from src.supervised import REGRESSION_MODEL

logger = logging.getLogger(__name__)

DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
DAY_GROUPS = {"weekday": [0, 1, 2, 3, 4], "weekend": [5, 6]}
WEATHER_GROUP = {"Clear": "dry", "Clouds": "dry", "Haze": "dry", "Smoke": "dry",
                 "Rain": "wet", "Drizzle": "wet", "Thunderstorm": "wet", "Squall": "wet",
                 "Mist": "low visibility", "Fog": "low visibility", "Snow": "snow"}
WEATHER_WORDS = {"Clear": "clear", "Clouds": "cloudy", "Rain": "rainy", "Drizzle": "drizzly",
                 "Snow": "snowy", "Thunderstorm": "stormy", "Mist": "misty", "Fog": "foggy",
                 "Haze": "hazy", "Smoke": "smoky", "Squall": "squally"}


class RecommendationError(ValueError):
    """Raised when the user's request cannot be answered."""


class TravelRecommender:
    def __init__(self, history: pd.DataFrame):
        self.history = history.assign(weather_group=history["weather_main"].map(WEATHER_GROUP))
        model_path = tracking.production_model_path(REGRESSION_MODEL)
        self.model = joblib.load(model_path)
        self.model_name = model_path.stem.split("__")[-1]
        logger.info("Recommender loaded production model '%s' and %d historical hours",
                    self.model_name, len(history))

    # ------------------------------------------------------------------
    def _typical_weather(self, month: int, weather: str) -> dict:
        """Median temperature/rain/snow/clouds for this month and weather type."""
        h = self.history
        subset = h[(h["month"] == month) & (h["weather_main"] == weather)]
        if len(subset) < 20:
            subset = h[h["month"] == month]
            logger.debug("Few %s hours in month %d; using all weather for typical values", weather, month)
        typical = {col: float(subset[col].median()) for col in ["temp_c", "rain_1h", "snow_1h", "clouds_all"]}
        if weather in {"Rain", "Drizzle", "Thunderstorm"} and typical["rain_1h"] == 0:
            typical["rain_1h"] = 0.5
        if weather == "Snow" and typical["snow_1h"] == 0:
            typical["snow_1h"] = 0.1
        return typical

    def _historical_congestion(self, days: list, weather: str) -> pd.Series:
        """% of past hours congested, by hour, for these days (and weather group if enough data)."""
        h = self.history[self.history["day_of_week"].isin(days)]
        same_weather = h[h["weather_group"] == WEATHER_GROUP.get(weather)]
        source = same_weather if len(same_weather) >= 24 * 30 else h
        return source.groupby("hour")["traffic_volume"].apply(lambda s: 100 * (s > 5500).mean())

    def _predict_hours(self, days: list, month: int, weather: str, hours: list,
                       is_holiday: int) -> pd.Series:
        typical = self._typical_weather(month, weather)
        rows = []
        for day in days:
            first = pd.Timestamp(year=2018, month=month, day=1)
            date = first + pd.Timedelta(days=(day - first.dayofweek) % 7)
            for hour in hours:
                rows.append(make_feature_row(date + pd.Timedelta(hours=hour), weather,
                                             is_holiday=is_holiday, **typical).assign(hour_key=hour))
        frame = pd.concat(rows, ignore_index=True)
        frame["predicted"] = self.model.predict(frame[config.FEATURE_COLUMNS])
        return frame.groupby("hour_key")["predicted"].mean()

    # ------------------------------------------------------------------
    def recommend(self, day: str = "weekday", weather: str = "Clear", month: int = 6,
                  earliest: int = 6, latest: int = 20, window_hours: int = 1,
                  is_holiday: bool = False) -> dict:
        day_key = day.strip().lower()
        if day_key in DAY_GROUPS:
            days, day_label = DAY_GROUPS[day_key], f"a {day_key}"
        elif day_key.title() in DAY_NAMES:
            days, day_label = [DAY_NAMES.index(day_key.title())], f"a {day_key.title()}"
        else:
            raise RecommendationError(f"Unknown day '{day}'. Use a day name, 'weekday' or 'weekend'.")
        weather = weather.strip().title()
        if weather not in config.WEATHER_TYPES:
            raise RecommendationError(f"Unknown weather '{weather}'. Choose from: "
                                      f"{', '.join(config.WEATHER_TYPES)}")
        if not 1 <= month <= 12:
            raise RecommendationError(f"Month must be 1-12, got {month}.")
        if not (0 <= earliest < latest <= 23):
            raise RecommendationError(f"Need 0 <= earliest < latest <= 23, got {earliest}-{latest}.")
        if not 1 <= window_hours <= latest - earliest + 1:
            raise RecommendationError("Window length must fit inside the earliest-latest range.")

        hours = list(range(earliest, latest + 1))
        predicted = self._predict_hours(days, month, weather, hours, int(is_holiday))
        congestion = self._historical_congestion(days, weather).reindex(hours).fillna(0)

        # Score every possible window of `window_hours` consecutive hours
        starts = hours[: len(hours) - window_hours + 1]
        scores = {s: predicted.loc[s:s + window_hours - 1].mean() for s in starts}
        best = min(scores, key=scores.get)
        worst = max(scores, key=scores.get)
        best_cong = congestion.loc[best:best + window_hours - 1].mean()
        worst_cong = congestion.loc[worst:worst + window_hours - 1].mean()
        saving = 100 * (scores[worst] - scores[best]) / scores[worst]
        logger.debug("Predicted volume by hour: %s", predicted.round(0).to_dict())

        weather_word = WEATHER_WORDS.get(weather, weather.lower())
        holiday_text = " public-holiday" if is_holiday else ""
        message = (
            f"For {day_label}{holiday_text} journey in {weather_word} weather, consider travelling "
            f"between {best:02d}:00 and {best + window_hours:02d}:00, when traffic is typically "
            f"around {scores[best]:,.0f} vehicles per hour and congestion has occurred in "
            f"{best_cong:.0f}% of similar hours. If possible, avoid {worst:02d}:00-"
            f"{worst + window_hours:02d}:00 (about {scores[worst]:,.0f} vehicles per hour, "
            f"congested {worst_cong:.0f}% of the time) - travelling in the recommended window "
            f"means roughly {saving:.0f}% less traffic."
        )
        return {"day": day, "weather": weather, "month": month, "earliest": earliest,
                "latest": latest, "window_hours": window_hours,
                "recommended_start": best, "recommended_volume": round(scores[best]),
                "recommended_congestion_pct": round(best_cong, 1),
                "avoid_start": worst, "avoid_volume": round(scores[worst]),
                "avoid_congestion_pct": round(worst_cong, 1), "traffic_reduction_pct": round(saving, 1),
                "model": self.model_name, "recommendation": message,
                "hourly_prediction": {int(k): int(round(v)) for k, v in predicted.items()}}


def run_examples(history: pd.DataFrame) -> pd.DataFrame:
    """Generate a set of example recommendations and save them to a CSV."""
    recommender = TravelRecommender(history)
    scenarios = [
        {"day": "weekday", "weather": "Clear", "month": 6, "earliest": 6, "latest": 20},
        {"day": "Friday", "weather": "Rain", "month": 10, "earliest": 12, "latest": 19},
        {"day": "Monday", "weather": "Snow", "month": 1, "earliest": 6, "latest": 10},
        {"day": "weekend", "weather": "Clouds", "month": 8, "earliest": 8, "latest": 20,
         "window_hours": 2},
        {"day": "Wednesday", "weather": "Fog", "month": 11, "earliest": 14, "latest": 19},
    ]
    results = []
    for scenario in scenarios:
        result = recommender.recommend(**scenario)
        logger.info("Recommendation: %s", result["recommendation"])
        results.append({k: v for k, v in result.items() if k != "hourly_prediction"})
    table = pd.DataFrame(results)
    path = config.OUTPUTS_DIR / "recommendations" / "example_recommendations.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    logger.info("Saved example recommendations: %s", path)
    return table


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit("Run 'python recommend.py --help' instead.")
