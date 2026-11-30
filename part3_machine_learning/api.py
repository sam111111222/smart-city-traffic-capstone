"""
api.py - Task 6.3: Deployment mock-up (Flask REST API).

Serves the PRODUCTION regression and classification models from the registry.

Endpoints
---------
GET  /health      -> service status and the model versions being served
POST /predict     -> predicted traffic volume, congestion category and
                     PROXY high-risk probability for one hour
POST /recommend   -> plain-language travel-time recommendation (Task 5)

Example request body for /predict:
    {"datetime": "2018-09-14 08:00", "weather_main": "Rain", "temp_c": 12.5,
     "rain_1h": 0.8, "is_holiday": 0}

Run the server:      python api.py            (http://127.0.0.1:5000)
Try it without a server: python api_demo.py
Logs: logs/api.log
"""

import logging
import sys

import joblib
import pandas as pd
from flask import Flask, jsonify, request

from src import config, tracking
from src.data_prep import load_dataset, make_feature_row
from src.recommender import RecommendationError, TravelRecommender
from src.supervised import CLASSIFICATION_MODEL, REGRESSION_MODEL

logger = logging.getLogger(__name__)


class InvalidRequest(ValueError):
    """Raised when the request body is missing fields or has bad values."""


def _production_entry(model_name: str) -> dict:
    for entry in tracking.load_registry():
        if entry["model_name"] == model_name and entry["stage"] == "production":
            return entry
    raise FileNotFoundError(f"No production version of '{model_name}'. Run 'python run_all.py' first.")


def parse_predict_body(body: dict) -> dict:
    if not isinstance(body, dict):
        raise InvalidRequest("Request body must be a JSON object.")
    missing = [field for field in ("datetime", "weather_main", "temp_c") if field not in body]
    if missing:
        raise InvalidRequest(f"Missing required field(s): {', '.join(missing)}")
    try:
        when = pd.to_datetime(str(body["datetime"]).strip(), format="%Y-%m-%d %H:%M")
    except (ValueError, TypeError):
        raise InvalidRequest(f"Invalid datetime '{body['datetime']}'. Use 'YYYY-MM-DD HH:MM'.") from None
    weather = str(body["weather_main"]).strip().title()
    if weather not in config.WEATHER_TYPES:
        raise InvalidRequest(f"Unknown weather_main '{body['weather_main']}'. "
                             f"Choose from: {', '.join(config.WEATHER_TYPES)}")
    try:
        values = {"temp_c": float(body["temp_c"]), "rain_1h": float(body.get("rain_1h", 0)),
                  "snow_1h": float(body.get("snow_1h", 0)), "clouds_all": float(body.get("clouds_all", 50)),
                  "is_holiday": int(body.get("is_holiday", 0))}
    except (ValueError, TypeError):
        raise InvalidRequest("temp_c, rain_1h, snow_1h, clouds_all and is_holiday must be numbers.") from None
    if not -50 <= values["temp_c"] <= 50:
        raise InvalidRequest(f"temp_c {values['temp_c']} is outside the plausible range -50 to 50.")
    return {"when": when, "weather": weather, **values}


def create_app() -> Flask:
    """Build the Flask app and load the production models once at start-up."""
    app = Flask(__name__)
    reg_entry, clf_entry = _production_entry(REGRESSION_MODEL), _production_entry(CLASSIFICATION_MODEL)
    regressor = joblib.load(config.PROJECT_DIR / reg_entry["model_path"])
    classifier = joblib.load(config.PROJECT_DIR / clf_entry["model_path"])
    history = load_dataset()
    q1, q2, q3 = history["traffic_volume"].quantile([0.25, 0.5, 0.75]).values
    recommender = TravelRecommender(history)
    served = {"regression": f"{reg_entry['algorithm']} v{reg_entry['version']}",
              "classification": f"{clf_entry['algorithm']} v{clf_entry['version']}"}
    logger.info("API ready. Serving regression %s and classification %s",
                served["regression"], served["classification"])

    def category(volume: float) -> str:
        return "Low" if volume <= q1 else "Medium" if volume <= q2 else "High" if volume <= q3 else "Severe"

    @app.get("/health")
    def health():
        logger.info("GET /health")
        return jsonify({"status": "ok", "models": served})

    @app.post("/predict")
    def predict():
        body = request.get_json(silent=True)
        logger.info("POST /predict called with: %s", body)
        try:
            data = parse_predict_body(body)
        except InvalidRequest as error:
            logger.error("POST /predict rejected: %s", error)
            return jsonify({"error": str(error)}), 400

        features = make_feature_row(data["when"], data["weather"], data["temp_c"], data["rain_1h"],
                                    data["snow_1h"], data["clouds_all"], data["is_holiday"])
        volume = float(regressor.predict(features)[0])
        risk = float(classifier.predict_proba(features)[0, 1])
        response = {
            "datetime": data["when"].strftime("%Y-%m-%d %H:%M"),
            "predicted_traffic_volume": round(volume),
            "congestion_category": category(volume),
            "high_risk_probability": round(risk, 3),
            "high_risk_flag": risk >= 0.5,
            "note": "high_risk is a PROXY label (congestion + severe/low-visibility weather), "
                    "not a prediction of real accidents.",
            "models": served,
        }
        logger.info("Prediction returned: volume=%d, category=%s, risk=%.3f",
                    response["predicted_traffic_volume"], response["congestion_category"], risk)
        return jsonify(response)

    @app.post("/recommend")
    def recommend():
        body = request.get_json(silent=True) or {}
        logger.info("POST /recommend called with: %s", body)
        try:
            result = recommender.recommend(
                day=str(body.get("day", "weekday")), weather=str(body.get("weather", "Clear")),
                month=int(body.get("month", 6)), earliest=int(body.get("earliest", 6)),
                latest=int(body.get("latest", 20)), window_hours=int(body.get("window_hours", 1)),
                is_holiday=bool(body.get("is_holiday", False)))
        except (RecommendationError, ValueError, TypeError) as error:
            logger.error("POST /recommend rejected: %s", error)
            return jsonify({"error": str(error)}), 400
        return jsonify(result)

    return app


if __name__ == "__main__":
    config.setup_logging("api")
    try:
        application = create_app()
    except FileNotFoundError as error:
        logger.error("%s", error)
        sys.exit(1)
    logger.info("Starting API at http://127.0.0.1:5000  (press Ctrl+C to stop)")
    application.run(host="127.0.0.1", port=5000, debug=False)
