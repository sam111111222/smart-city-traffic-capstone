"""
recommend.py - Command-line travel recommendation tool (Task 5).

Examples
--------
    python recommend.py --day weekday --weather Clear
    python recommend.py --day Friday --weather Rain --month 10 --earliest 12 --latest 19
    python recommend.py --day weekend --weather Snow --month 1 --window 2
    python recommend.py --day Monday --weather Clear --holiday

Run `python run_all.py` once first so the models exist.
Logs go to logs/recommend.log; print() is used only for the answer itself.
"""

import argparse
import logging
import sys

from src import config

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recommend the best time to travel on westbound I-94.")
    parser.add_argument("--day", default="weekday",
                        help="Day name (e.g. Friday), 'weekday' or 'weekend' (default: weekday)")
    parser.add_argument("--weather", default="Clear",
                        help="Weather: Clear, Clouds, Rain, Drizzle, Snow, Thunderstorm, Mist, Fog, "
                             "Haze, Smoke, Squall (default: Clear)")
    parser.add_argument("--month", type=int, default=6, help="Month 1-12 (default: 6)")
    parser.add_argument("--earliest", type=int, default=6, help="Earliest start hour 0-23 (default: 6)")
    parser.add_argument("--latest", type=int, default=20, help="Latest hour 0-23 (default: 20)")
    parser.add_argument("--window", type=int, default=1, help="Length of travel window in hours (default: 1)")
    parser.add_argument("--holiday", action="store_true", help="The journey is on a public holiday")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config.setup_logging("recommend")
    logger.info("Recommendation requested with arguments: %s", vars(args))

    from src.data_prep import load_dataset
    from src.recommender import RecommendationError, TravelRecommender

    try:
        recommender = TravelRecommender(load_dataset())
        result = recommender.recommend(day=args.day, weather=args.weather, month=args.month,
                                       earliest=args.earliest, latest=args.latest,
                                       window_hours=args.window, is_holiday=args.holiday)
    except RecommendationError as error:
        logger.error("Invalid request: %s", error)
        return 2
    except FileNotFoundError as error:
        logger.error("%s", error)
        return 1

    print("\n" + result["recommendation"] + "\n")
    print("Predicted traffic by hour (vehicles per hour):")
    peak = max(result["hourly_prediction"].values())
    for hour, volume in result["hourly_prediction"].items():
        bar = "#" * int(round(30 * volume / peak))
        marker = "  <- recommended" if hour == result["recommended_start"] else ""
        print(f"  {hour:02d}:00  {volume:>6,}  {bar}{marker}")
    print(f"\n(Model: {result['model']}. Based on historical I-94 data, 2012-2018.)")
    logger.info("Recommendation returned: start %02d:00, %d-hour window",
                result["recommended_start"], result["window_hours"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
