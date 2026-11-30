"""
deep_learning.py - Task 3: Neural network for demand prediction + explainability.

Model
-----
A multi-layer perceptron (feed-forward neural network) predicting hourly
traffic_volume from the same feature set as Task 1:
    input (32 features) -> 64 ReLU units -> 32 ReLU units -> 1 output
Inputs and the target are standardised; early stopping holds back 10% of the
training data to stop training when validation error stops improving.

Why not an LSTM? An LSTM needs a deep-learning framework (PyTorch/TensorFlow)
and continuous sequences, but this data has large gaps (e.g. Aug 2014 - Jun 2015)
and one row per hour only after de-duplication. A feed-forward network on the
engineered time features is simpler, reproducible and directly comparable with
the Task 1 models. (The brief lists "a neural network for demand prediction" as
an accepted option.)

Explainability
--------------
1. Permutation importance on the neural network itself (model-agnostic):
   shuffle one feature at a time and measure how much the error increases.
2. SHAP (TreeExplainer) on the Random Forest regressor from Task 1, trained on
   the same problem. Neural networks are slow/approximate to explain with SHAP,
   so - as the brief allows - SHAP is applied to a comparable tree model.
"""

import logging

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import TransformedTargetRegressor  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.neural_network import MLPRegressor  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src import config, tracking  # noqa: E402
from src.supervised import REGRESSION_MODEL, regression_metrics  # noqa: E402

logger = logging.getLogger(__name__)

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    shap = None
    SHAP_AVAILABLE = False

MLP_PARAMS = {"hidden_layer_sizes": (64, 32), "activation": "relu", "alpha": 1e-4,
              "learning_rate_init": 1e-3, "max_iter": 300, "early_stopping": True,
              "validation_fraction": 0.1, "n_iter_no_change": 15}


def build_mlp() -> TransformedTargetRegressor:
    network = make_pipeline(StandardScaler(),
                            MLPRegressor(random_state=config.RANDOM_STATE, **MLP_PARAMS))
    return TransformedTargetRegressor(regressor=network, transformer=StandardScaler())


def train_neural_network(train: pd.DataFrame, test: pd.DataFrame):
    X_train, y_train = train[config.FEATURE_COLUMNS], train["traffic_volume"]
    X_test, y_test = test[config.FEATURE_COLUMNS], test["traffic_volume"]

    model = build_mlp()
    model.fit(X_train, y_train)
    mlp = model.regressor_[-1]
    logger.info("Neural network trained: %d epochs, best validation score (R2 on scaled target) = %.3f",
                mlp.n_iter_, mlp.best_validation_score_)
    logger.debug("Final training loss = %.4f", mlp.loss_)

    metrics = regression_metrics(y_test, model.predict(X_test))
    logger.info("Neural network (MLP) on 2018 test data: MAE = %.1f, RMSE = %.1f, R2 = %.3f",
                metrics["MAE"], metrics["RMSE"], metrics["R2"])

    path = config.MODELS_DIR / f"{REGRESSION_MODEL}__NeuralNetworkMLP.joblib"
    joblib.dump(model, path, compress=3)
    logger.info("Saved model: %s", path)
    loss_plot = _plot_loss_curve(mlp)
    params = {"algorithm": "MLPRegressor", **{k: str(v) for k, v in MLP_PARAMS.items()},
              "epochs_run": mlp.n_iter_}
    run_id = tracking.log_run("traffic_volume_regression", "NeuralNetworkMLP", params, metrics,
                              model=model, registered_name=REGRESSION_MODEL,
                              tags={"task": "Task 3 - deep learning"}, artifacts=[loss_plot])
    tracking.register_version(REGRESSION_MODEL, "NeuralNetworkMLP", path, MLP_PARAMS, metrics, run_id,
                              notes="Feed-forward neural network (64-32)")
    tracking.promote_best(REGRESSION_MODEL, "MAE", higher_is_better=False)
    return model, metrics


def explain_with_permutation(model, test: pd.DataFrame, n_rows: int = 2000) -> pd.DataFrame:
    sample = test.sample(n=min(n_rows, len(test)), random_state=config.RANDOM_STATE)
    result = permutation_importance(model, sample[config.FEATURE_COLUMNS], sample["traffic_volume"],
                                    n_repeats=5, random_state=config.RANDOM_STATE,
                                    scoring="neg_mean_absolute_error", n_jobs=-1)
    table = (pd.DataFrame({"feature": config.FEATURE_COLUMNS,
                           "mae_increase": result.importances_mean,
                           "std": result.importances_std})
             .sort_values("mae_increase", ascending=False))
    top = table.head(5)
    logger.info("Permutation importance (neural network) - top 5 features by MAE increase: %s",
                ", ".join(f"{f} (+{v:.0f})" for f, v in zip(top["feature"], top["mae_increase"])))
    _save_csv(table.round(2), "permutation_importance_mlp.csv")
    _plot_importance(table.head(12), "mae_increase",
                     "Neural network: permutation importance (top 12)",
                     "Increase in MAE when the feature is shuffled (vehicles)",
                     "task3_permutation_importance_mlp.png")
    return table


def explain_with_shap(test: pd.DataFrame, n_rows: int = 300):
    if not SHAP_AVAILABLE:
        logger.warning("SHAP is not installed; SHAP explanation skipped (install with: pip install shap)")
        return None
    rf_path = config.MODELS_DIR / f"{REGRESSION_MODEL}__RandomForest.joblib"
    if not rf_path.exists():
        logger.warning("Random Forest model not found at %s; run the 'supervised' step first", rf_path)
        return None

    model = joblib.load(rf_path)
    sample = test[config.FEATURE_COLUMNS].sample(n=min(n_rows, len(test)),
                                                 random_state=config.RANDOM_STATE)
    explainer = shap.TreeExplainer(model)
    shap_values = np.asarray(explainer.shap_values(sample))
    logger.info("Computed SHAP values for %d test rows with the Random Forest regressor", len(sample))
    logger.debug("SHAP expected (base) value = %.1f", float(np.ravel(explainer.expected_value)[0]))

    table = (pd.DataFrame({"feature": config.FEATURE_COLUMNS,
                           "mean_abs_shap": np.abs(shap_values).mean(axis=0)})
             .sort_values("mean_abs_shap", ascending=False))
    top = table.head(5)
    logger.info("SHAP - top 5 features by mean |SHAP| (vehicles): %s",
                ", ".join(f"{f} ({v:.0f})" for f, v in zip(top["feature"], top["mean_abs_shap"])))
    _save_csv(table.round(2), "shap_importance_random_forest.csv")

    shap.summary_plot(shap_values, sample, show=False, max_display=12)
    fig = plt.gcf()
    fig.suptitle("SHAP summary - Random Forest traffic volume model", fontweight="bold")
    _save_fig(fig, "task3_shap_summary.png")

    shap.summary_plot(shap_values, sample, plot_type="bar", show=False, max_display=12)
    fig = plt.gcf()
    fig.suptitle("SHAP: average impact on predicted traffic volume", fontweight="bold")
    _save_fig(fig, "task3_shap_bar.png")
    return table


# ---------------------------------------------------------------------------
def _plot_loss_curve(mlp) -> str:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(mlp.loss_curve_, color="#257de0", linewidth=2, label="Training loss")
    if getattr(mlp, "validation_scores_", None):
        ax2 = ax.twinx()
        ax2.plot(mlp.validation_scores_, color="#f47230", linewidth=2, label="Validation R2")
        ax2.set_ylabel("Validation R2 (scaled target)")
        ax2.legend(frameon=False, loc="center right")
    ax.set_title("Neural network training", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training loss")
    ax.legend(frameon=False, loc="upper right")
    return str(_save_fig(fig, "task3_mlp_training_curve.png"))


def _plot_importance(table, column, title, xlabel, filename) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ordered = table.iloc[::-1]
    ax.barh(ordered["feature"], ordered[column], color="#257de0", height=0.65)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color="#e6e6e6")
    ax.spines[["top", "right"]].set_visible(False)
    _save_fig(fig, filename)


def _save_csv(table: pd.DataFrame, filename: str) -> None:
    path = config.OUTPUTS_DIR / "explainability" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    logger.info("Saved table: %s", path)


def _save_fig(fig, filename: str):
    path = config.FIGURES_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", path)
    return path


def run(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    model, metrics = train_neural_network(train, test)
    permutation = explain_with_permutation(model, test)
    shap_table = explain_with_shap(test)
    return {"metrics": metrics, "permutation": permutation, "shap": shap_table}
