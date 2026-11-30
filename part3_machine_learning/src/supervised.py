"""
supervised.py - Task 1: Supervised machine learning models.

Both models use the SAME feature set (config.FEATURE_COLUMNS): time features,
holiday flag, cyclical encodings of hour/day/month and weather encodings.

Regression (predict traffic_volume):
    v1  LinearRegression (baseline)
    v2  RandomForestRegressor
    v3  HistGradientBoostingRegressor
    Metrics: MAE, R-squared (plus RMSE for context)

Classification (predict the PROXY high_risk label):
    v1  LogisticRegression (baseline, class_weight="balanced")
    v2  RandomForestClassifier (class_weight="balanced")
    Metrics: accuracy, precision, recall, F1, ROC AUC

Train = before 2018, test = 2018 (chronological split, no shuffling), so every
score is measured on a later period the model has never seen.
"""

import json
import logging

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import (HistGradientBoostingRegressor, RandomForestClassifier,  # noqa: E402
                              RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression  # noqa: E402
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,  # noqa: E402
                             mean_absolute_error, mean_squared_error, precision_score,
                             r2_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src import config, tracking  # noqa: E402

logger = logging.getLogger(__name__)

REGRESSION_MODEL = "traffic_volume_regressor"
CLASSIFICATION_MODEL = "high_risk_classifier"


def regression_candidates() -> dict:
    return {
        "LinearRegression": (make_pipeline(StandardScaler(), LinearRegression()), {}),
        "RandomForest": (RandomForestRegressor(n_estimators=100, max_depth=14, min_samples_leaf=5,
                                               n_jobs=-1, random_state=config.RANDOM_STATE),
                         {"n_estimators": 100, "max_depth": 14, "min_samples_leaf": 5}),
        "HistGradientBoosting": (HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08,
                                                               max_leaf_nodes=48,
                                                               random_state=config.RANDOM_STATE),
                                 {"max_iter": 400, "learning_rate": 0.08, "max_leaf_nodes": 48}),
    }


def classification_candidates() -> dict:
    return {
        "LogisticRegression": (make_pipeline(StandardScaler(),
                                             LogisticRegression(max_iter=2000, class_weight="balanced")),
                               {"class_weight": "balanced", "max_iter": 2000}),
        "RandomForest": (RandomForestClassifier(n_estimators=200, max_depth=14, min_samples_leaf=3,
                                                class_weight="balanced", n_jobs=-1,
                                                random_state=config.RANDOM_STATE),
                         {"n_estimators": 200, "max_depth": 14, "min_samples_leaf": 3,
                          "class_weight": "balanced"}),
    }


def regression_metrics(y_true, y_pred) -> dict:
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
            "R2": r2_score(y_true, y_pred)}


def classification_metrics(y_true, y_pred, y_prob) -> dict:
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, y_prob)}


def _save_model(model, name: str, algorithm: str):
    path = config.MODELS_DIR / f"{name}__{algorithm}.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)  # compressed to keep files small for GitHub
    logger.info("Saved model: %s", path)
    return path


def train_regression(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    X_train, y_train = train[config.FEATURE_COLUMNS], train["traffic_volume"]
    X_test, y_test = test[config.FEATURE_COLUMNS], test["traffic_volume"]
    logger.info("Regression: %d training rows, %d test rows, %d features",
                len(X_train), len(X_test), X_train.shape[1])

    results = []
    for algorithm, (model, params) in regression_candidates().items():
        model.fit(X_train, y_train)
        metrics = regression_metrics(y_test, model.predict(X_test))
        logger.info("Regression %-20s MAE = %7.1f   RMSE = %7.1f   R2 = %.3f",
                    algorithm, metrics["MAE"], metrics["RMSE"], metrics["R2"])
        path = _save_model(model, REGRESSION_MODEL, algorithm)
        run_id = tracking.log_run("traffic_volume_regression", algorithm,
                                  {"algorithm": algorithm, "n_features": X_train.shape[1],
                                   "train_rows": len(X_train), **params},
                                  metrics, model=model, registered_name=REGRESSION_MODEL,
                                  tags={"task": "Task 1 - regression", "target": "traffic_volume"})
        tracking.register_version(REGRESSION_MODEL, algorithm, path, params, metrics, run_id)
        results.append({"model": algorithm, **metrics})

    tracking.promote_best(REGRESSION_MODEL, "MAE", higher_is_better=False)
    table = pd.DataFrame(results).round(3)
    _save_table(table, "regression_metrics.csv")
    return table


def train_classification(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    X_train, y_train = train[config.FEATURE_COLUMNS], train["high_risk"]
    X_test, y_test = test[config.FEATURE_COLUMNS], test["high_risk"]
    logger.info("Classification (PROXY label): %d training rows (%.1f%% high risk), "
                "%d test rows (%.1f%% high risk)", len(X_train), 100 * y_train.mean(),
                len(X_test), 100 * y_test.mean())

    results, best_model, best_auc = [], None, -1
    for algorithm, (model, params) in classification_candidates().items():
        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)
        metrics = classification_metrics(y_test, y_pred, y_prob)
        logger.info("Classification %-18s acc = %.3f  precision = %.3f  recall = %.3f  "
                    "F1 = %.3f  ROC AUC = %.3f", algorithm, metrics["accuracy"],
                    metrics["precision"], metrics["recall"], metrics["f1"], metrics["roc_auc"])
        path = _save_model(model, CLASSIFICATION_MODEL, algorithm)
        run_id = tracking.log_run("high_risk_classification", algorithm,
                                  {"algorithm": algorithm, "threshold": 0.5,
                                   "n_features": X_train.shape[1], **params},
                                  metrics, model=model, registered_name=CLASSIFICATION_MODEL,
                                  tags={"task": "Task 1 - classification",
                                        "target": "high_risk (PROXY label)"})
        tracking.register_version(CLASSIFICATION_MODEL, algorithm, path, params, metrics, run_id,
                                  notes="Trained on a PROXY accident-risk label, not real accidents")
        results.append({"model": algorithm, **metrics})
        if metrics["roc_auc"] > best_auc:
            best_model, best_auc, best_name = model, metrics["roc_auc"], algorithm

    tracking.promote_best(CLASSIFICATION_MODEL, "roc_auc", higher_is_better=True)
    _plot_confusion_matrix(best_model, X_test, y_test, best_name)
    table = pd.DataFrame(results).round(3)
    _save_table(table, "classification_metrics.csv")
    return table


def _plot_confusion_matrix(model, X_test, y_test, name: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, ax=ax, cmap="Blues",
                                          display_labels=["Not high risk", "High risk"],
                                          colorbar=False)
    ax.set_title(f"Confusion matrix - {name} (2018 test data)")
    path = config.FIGURES_DIR / "task1_confusion_matrix.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    logger.info("Saved figure: %s", path)


def _save_table(table: pd.DataFrame, filename: str) -> None:
    path = config.OUTPUTS_DIR / "metrics" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    logger.info("Saved metrics table: %s", path)


def run(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Train and compare both model families. Starts a fresh version history for this run."""
    if config.REGISTRY_FILE.exists():
        config.REGISTRY_FILE.unlink()
        logger.info("Started a fresh model registry for this run (full history stays in MLflow)")
    regression = train_regression(train, test)
    classification = train_classification(train, test)
    summary = {"regression": regression.to_dict("records"),
               "classification": classification.to_dict("records")}
    (config.OUTPUTS_DIR / "metrics" / "task1_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    return summary
