# Capstone Part 3 – Machine Learning for Smart-City Mobility

Machine learning models, explainability, MLOps and a travel-time recommendation
system built on hourly westbound I-94 traffic data (Minneapolis–St Paul, 2012–2018).
Part 3 reuses the cleaning and feature-engineering pipeline from Part 2.

> ## ⚠️ Accident data: documented PROXY, not real accidents
> **No real accident dataset was sourced.** The classification task uses a
> **proxy accident-risk label** (`high_risk`), defined as in the brief:
>
> *An hour is high risk when congestion is **High or Severe** (traffic above the
> median, 3,427 vehicles/hour) **and** the weather is severe (**Snow,
> Thunderstorm or Squall**) **or** low-visibility (**Fog, Mist, Haze or Smoke**).*
>
> 2,964 of 40,575 hours (7.3%) are labelled high risk. This label only
> demonstrates the classification workflow. **It must not be interpreted as a
> prediction of real accidents.** See `reports/` for the risks of this proxy.

## Project structure

```
capstone_part3/
├── run_all.py               # Entry point: runs every modelling task in order
├── recommend.py             # Task 5: command-line travel recommendation tool
├── api.py                   # Task 6.3: Flask API serving the production models
├── api_demo.py              # Task 6.3: sends example requests to the API (no server needed)
├── src/
│   ├── config.py            # Paths, constants, feature list, logging setup
│   ├── cleaning.py          # Data loading, validation and cleaning (from Part 2)
│   ├── feature_engineering.py  # Feature engineering (from Part 2)
│   ├── data_prep.py         # Congestion category, PROXY label, chronological split
│   ├── supervised.py        # Task 1: regression and classification models
│   ├── unsupervised.py      # Task 2: K-means clustering and association rules
│   ├── deep_learning.py     # Task 3: neural network + SHAP / permutation importance
│   ├── tracking.py          # Task 4 / 6.1 / 6.2: MLflow tracking and model registry
│   ├── recommender.py       # Task 5: recommendation engine
│   └── monitoring.py        # Task 6.4 / 6.5: drift monitoring and PASS/ALERT dashboard
├── data/raw/                # Metro_Interstate_Traffic_Volume.csv (input)
├── models/                  # Saved models (.joblib) + model_registry.json (versions)
├── mlflow.db, mlruns/       # MLflow experiment tracking (runs, metrics, model registry)
├── outputs/
│   ├── metrics/             # Model comparison tables
│   ├── unsupervised/        # Cluster profiles, association rules
│   ├── explainability/      # SHAP and permutation importance tables
│   ├── recommendations/     # Example recommendations
│   ├── monitoring/          # Monitoring report, summary and HTML dashboard
│   └── figures/             # All charts
├── logs/                    # Log files from each entry point
├── reports/                 # Final capstone report, bias & fairness report
├── requirements.txt
└── README.md
```

## How to run

**1. Set up** (once):

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

**2. Run every modelling task** (about 1–2 minutes):

```bash
python run_all.py
python run_all.py --steps supervised monitoring   # only some steps
python run_all.py --debug                         # include DEBUG values
```

**3. View MLflow experiments:**

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Then open http://127.0.0.1:5000 in a browser.

**4. Get a travel recommendation:**

```bash
python recommend.py --day weekday --weather Clear
python recommend.py --day Friday --weather Rain --month 10 --earliest 12 --latest 19
python recommend.py --day weekend --weather Snow --month 1 --window 2
```

**5. Try the API:**

```bash
python api_demo.py      # sends example requests and prints the responses
python api.py           # or run the real server at http://127.0.0.1:5000
```
Example request: `POST /predict` with
`{"datetime": "2018-09-14 08:00", "weather_main": "Rain", "temp_c": 12.5}`.

**6. Open the monitoring dashboard:** `outputs/monitoring/monitoring_dashboard.html`
(double-click to open in a browser).

## What each task does and the results

All models are trained on data **before 2018** and tested on **January–September 2018**
(a chronological split, so the test period is genuinely unseen).

**Common feature set (32 features):** hour, day of week, month, weekend flag,
weekday rush-hour flag, **holiday flag**, **cyclical sin/cos encodings** of hour,
day of week and month, temperature (°C), rain, snow, cloud cover, weather flags
(rain, snow, precipitation, low visibility, freezing) and **one-hot weather encodings**.

### Task 1 – Supervised models

| Regression (traffic volume) | MAE | R² |
|---|---|---|
| Linear Regression (baseline) | 538 | 0.876 |
| **Random Forest** | **218** | **0.964** |
| Histogram Gradient Boosting | 224 | 0.965 |

| Classification (PROXY high_risk) | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.974 | 0.763 | 0.993 | 0.863 | 0.996 |
| **Random Forest** | **0.984** | **0.840** | **0.994** | **0.911** | **0.997** |

The classifier's very high scores are expected and are a **limitation, not a success**:
the proxy label is built from weather and congestion, which the features largely
contain, so the model partly re-learns its own definition (see the bias report).

### Task 2 – Unsupervised learning

- **K-means** (hour as sin/cos, weather severity, traffic volume, weekend flag; k = 6
  chosen by silhouette score) finds: night weekday/weekend light traffic, midday weekend
  moderate traffic, a **midday adverse-weather** group, and busy weekday morning and
  afternoon groups.
- **Association rules** (Apriori-style, min support 1%, min confidence 50%): the
  highest-lift rules for severe congestion are weekday mornings (06:00–09:59), where
  congestion is severe ~87–92% of the time (lift ≈ 3.5–3.7). Plain-language versions
  are in `outputs/unsupervised/`.

### Task 3 – Neural network and explainability

- A feed-forward neural network (32 → 64 → 32 → 1, ReLU, early stopping) predicts
  traffic volume: **MAE 251, R² 0.959**.
- **Permutation importance** (on the neural network) and **SHAP** (TreeExplainer on the
  Random Forest trained on the same problem, as the brief allows) both show **time of
  day** dominates, followed by rush-hour and weekend flags; weather has a small effect.
- An LSTM was not used: the series has long gaps (Aug 2014 – Jun 2015) and an LSTM needs
  an extra deep-learning framework. The brief accepts a neural network for demand prediction.

### Task 4 – Advanced technique: MLflow

Every training run logs its **parameters, metrics, tags, artifacts and the model** to MLflow
(`mlflow.db` + `mlruns/`), and models are **registered** in the MLflow Model Registry, so
each retrain becomes a new numbered version.

### Task 5 – Recommendation system

For a chosen day (or weekday/weekend), month, weather and time range, the system predicts
hourly traffic with the **production regression model**, combines it with historical
congestion rates, and recommends the quietest window in plain language, e.g.:

> *For a Friday journey in rainy weather, consider travelling between 19:00 and 20:00, when
> traffic is typically around 3,861 vehicles per hour… If possible, avoid 16:00–17:00
> (about 5,863 vehicles per hour, congested 90% of the time).*

### Task 6 – MLOps

- **6.1 Versioning:** `models/model_registry.json` lists every version (algorithm, parameters,
  metrics, MLflow run id) and marks the best as `production` (lowest MAE / highest ROC AUC).
  Production models: Random Forest regressor v2 and Random Forest classifier v2.
- **6.2 Tracking:** MLflow experiments `traffic_volume_regression`, `high_risk_classification`,
  `unsupervised_learning` and `model_monitoring`.
- **6.3 Deployment:** Flask API with `/health`, `/predict` and `/recommend`; invalid input
  returns a clear 400 error.
- **6.4 Monitoring:** each month of 2018 is a production batch. Checks:
  **prediction-error drift** (batch MAE vs baseline) and **feature drift** (PSI vs the same
  calendar month in training, for temperature and traffic volume).
- **6.5 Alerting:** **PASS / Normal** or **ALERT / Requires investigation** (MAE > 1.3× baseline
  or PSI > 0.25). 5 of 9 live months raised an ALERT, mostly the unusually cold spring of
  2018 (April averaged 2.5 °C vs 6–9 °C in other years), and both simulated incidents
  (sensor fault, roadworks) were detected. Cloud-cover drift is reported for information
  only, because the column uses a few fixed codes whose usage changed between years.

### Task 7 – Responsible AI

See `reports/bias_fairness_report` and the governance and sustainability section of the
final capstone report.

## Logging

- Every module uses `logging.getLogger(__name__)`. Handlers are set up only by the entry
  points (`run_all.py`, `recommend.py`, `api.py`, `api_demo.py`) via `config.setup_logging()`.
- Logs go to the **console** and to **`logs/<entry point>.log`** (e.g. `logs/run_all.log`).
- Format: `timestamp | level | module | message`.

| Level | Used for |
|---|---|
| DEBUG | Internal values (quartiles, silhouette per k, PSI per feature, SHAP base value); only with `--debug` |
| INFO | Milestones: data loaded, model trained/saved, metrics, figure saved, API request |
| WARNING | Rows dropped or imputed, optional library missing, **monitoring ALERT** |
| ERROR | A step or request that cannot continue (missing file, invalid API/CLI input) |

`print()` is used only for answers shown to the user (`recommend.py`, `api_demo.py`).

## Reproducibility

- Fixed random seed (42) and a fixed chronological split.
- Package versions in `requirements.txt`.
- `data/processed/` is regenerated by `run_all.py` and is not stored in Git.
