"""
api_demo.py - Demonstrates the deployment mock-up without starting a server.

Uses Flask's built-in test client to send real requests to the API and prints
each request and response. Includes one invalid request to show error handling.

    python api_demo.py
"""

import json
import logging
import sys

from src import config

logger = logging.getLogger(__name__)

REQUESTS = [
    ("GET", "/health", None),
    ("POST", "/predict", {"datetime": "2018-09-14 08:00", "weather_main": "Clear", "temp_c": 15}),
    ("POST", "/predict", {"datetime": "2018-01-15 17:00", "weather_main": "Snow", "temp_c": -8,
                          "snow_1h": 0.2}),
    ("POST", "/predict", {"datetime": "2018-07-04 14:00", "weather_main": "Clouds", "temp_c": 27,
                          "is_holiday": 1}),
    ("POST", "/recommend", {"day": "Friday", "weather": "Rain", "month": 10,
                            "earliest": 12, "latest": 19}),
    ("POST", "/predict", {"datetime": "14/09/2018 8am", "weather_main": "Clear", "temp_c": 15}),
    ("POST", "/predict", {"datetime": "2018-09-14 08:00", "weather_main": "Sunny", "temp_c": 15}),
]


def main() -> int:
    config.setup_logging("api_demo")
    from api import create_app
    try:
        client = create_app().test_client()
    except FileNotFoundError as error:
        logger.error("%s", error)
        return 1

    for method, url, body in REQUESTS:
        response = client.get(url) if method == "GET" else client.post(url, json=body)
        result = response.get_json()
        result.pop("hourly_prediction", None)
        print(f"\n>>> {method} {url}" + (f"  {json.dumps(body)}" if body else ""))
        print(f"<<< {response.status_code}  {json.dumps(result, indent=2)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
