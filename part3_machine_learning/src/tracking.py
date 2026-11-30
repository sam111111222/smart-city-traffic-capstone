"""
tracking.py - Experiment tracking (MLflow) and model versioning helpers.

Task 4 (advanced technique) and Task 6.1/6.2 (versioning and experiment tracking).

* log_run(): records parameters, metrics, tags, artifacts and the model itself in
  MLflow, and registers the model in the MLflow Model Registry so each retrain
  becomes a new numbered version.
* register_version(): also keeps a plain JSON registry (models/model_registry.json)
  so versions and metrics can be read without opening MLflow.

MLflow stores runs in a local SQLite database (mlflow.db) with artifacts in
mlruns/. View them with:
    mlflow ui --backend-store-uri sqlite:///mlflow.db
If MLflow is not installed, tracking is skipped with a WARNING and the rest of
the project still runs.
"""

import json
import logging
from datetime import datetime
from pathlib import Path

from src import config

logger = logging.getLogger(__name__)

try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    mlflow = None
    MLFLOW_AVAILABLE = False

_warned = False


def _setup_experiment(experiment_name: str) -> bool:
    """Point MLflow at the local database and create the experiment if needed."""
    global _warned
    if not MLFLOW_AVAILABLE:
        if not _warned:
            logger.warning("MLflow is not installed; experiment tracking skipped "
                           "(install with: pip install mlflow)")
            _warned = True
        return False
    mlflow.set_tracking_uri(f"sqlite:///{config.MLFLOW_DB.as_posix()}")
    if mlflow.get_experiment_by_name(experiment_name) is None:
        mlflow.create_experiment(experiment_name,
                                 artifact_location=config.MLFLOW_ARTIFACTS.resolve().as_uri())
        logger.info("Created MLflow experiment '%s'", experiment_name)
    mlflow.set_experiment(experiment_name)
    return True


def _log_sklearn_model(model, registered_name: str) -> None:
    """Log and register a scikit-learn model.

    MLflow 3.x saves models with "skops" by default, which refuses tree models and
    neural networks unless their internal types are explicitly trusted. These are
    models we trained ourselves in this run, so we save them in MLflow's standard
    cloudpickle format instead. Older MLflow versions use pickle by default and do
    not have the `name` / `serialization_format` arguments, hence the fallbacks.
    """
    attempts = [
        {"name": "model", "serialization_format": "cloudpickle"},   # MLflow 3.x
        {"artifact_path": "model", "serialization_format": "cloudpickle"},  # MLflow 2.x
        {"artifact_path": "model"},                                   # older MLflow
    ]
    for kwargs in attempts:
        try:
            mlflow.sklearn.log_model(sk_model=model, registered_model_name=registered_name, **kwargs)
            return
        except TypeError:
            continue
    raise RuntimeError("This MLflow version does not accept any known log_model arguments")


def log_run(experiment: str, run_name: str, params: dict, metrics: dict, model=None,
            registered_name: str = None, tags: dict = None, artifacts: list = None):
    """Record one training run in MLflow. Returns the run id (or None if skipped)."""
    if not _setup_experiment(experiment):
        return None
    try:
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(params)
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            mlflow.set_tags(tags or {})
            for artifact in artifacts or []:
                if Path(artifact).exists():
                    mlflow.log_artifact(str(artifact))
            if model is not None and registered_name:
                try:
                    _log_sklearn_model(model, registered_name)
                except Exception as error:  # parameters and metrics are still recorded
                    logger.warning("MLflow could not store the model for run '%s' "
                                   "(parameters and metrics were still logged): %s",
                                   run_name, str(error).splitlines()[0])
            logger.info("MLflow run logged: experiment='%s', run='%s', id=%s",
                        experiment, run_name, run.info.run_id)
            return run.info.run_id
    except Exception:  # tracking must never stop the modelling pipeline
        logger.warning("MLflow logging failed for run '%s'; continuing without it",
                       run_name, exc_info=True)
        return None


def load_registry() -> list:
    if config.REGISTRY_FILE.exists():
        return json.loads(config.REGISTRY_FILE.read_text(encoding="utf-8"))
    return []


def register_version(model_name: str, algorithm: str, model_path: Path, params: dict,
                     metrics: dict, run_id: str = None, notes: str = "") -> dict:
    """Append a new version of `model_name` to models/model_registry.json."""
    registry = load_registry()
    version = 1 + sum(1 for entry in registry if entry["model_name"] == model_name)
    entry = {
        "model_name": model_name,
        "version": version,
        "algorithm": algorithm,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "model_path": str(Path(model_path).relative_to(config.PROJECT_DIR)),
        "params": {k: str(v) for k, v in params.items()},
        "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
        "mlflow_run_id": run_id,
        "stage": "candidate",
        "notes": notes,
    }
    registry.append(entry)
    config.REGISTRY_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.REGISTRY_FILE.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    logger.info("Registered %s version %d (%s)", model_name, version, algorithm)
    return entry


def promote_best(model_name: str, metric: str, higher_is_better: bool = True) -> dict:
    """Mark the best version of a model as 'production' and the rest as 'candidate'."""
    registry = load_registry()
    versions = [e for e in registry if e["model_name"] == model_name]
    if not versions:
        logger.warning("No versions of '%s' to promote", model_name)
        return {}
    best = (max if higher_is_better else min)(versions, key=lambda e: e["metrics"][metric])
    for entry in versions:
        entry["stage"] = "production" if entry is best else "candidate"
    config.REGISTRY_FILE.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    logger.info("Promoted %s version %d (%s) to production: %s = %.4f", model_name,
                best["version"], best["algorithm"], metric, best["metrics"][metric])
    return best


def production_model_path(model_name: str) -> Path:
    """Return the file path of the production version of a model."""
    for entry in load_registry():
        if entry["model_name"] == model_name and entry["stage"] == "production":
            return config.PROJECT_DIR / entry["model_path"]
    raise FileNotFoundError(f"No production version of '{model_name}' in the registry. "
                            "Run 'python run_all.py' first.")
