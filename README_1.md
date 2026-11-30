# Smart City Traffic Capstone – Final Portfolio

**Author:** Samuel Quek

An end-to-end traffic intelligence solution built on ~48,000 hourly records of
westbound I-94 traffic (MN DoT ATR station 301, between Minneapolis and St Paul,
2012–2018), with weather and holiday information.

Data source: Hogue, J. (2019). *Metro Interstate Traffic Volume* [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C5X60B

> **Accident data:** no real accident dataset was sourced. Part 3 uses a
> **documented proxy** accident-risk label (High/Severe congestion together with
> severe or low-visibility weather). It demonstrates the classification workflow
> only and is **not** a prediction of real accidents.

## Repository structure

```
smart-city-traffic-capstone/
├── README.md                     ← this file
├── reports/
│   └── Capstone Final Report_Samuel Quek.pdf   ← written report for all three parts
├── part1_data_analytics/         ← Part 1: SQL, statistics, Power BI
│   ├── sql/                      traffic.db (SQLite) + traffic_analysis.sql
│   └── powerbi/                  Traffic Data Dashboard.pbix
├── part2_python/                 ← Part 2: reproducible Python pipeline
│   ├── pipeline.py, feature_engineering.py, visualizations.py
│   ├── cli_app/                  command-line analytics app
│   ├── figures/                  generated charts
│   ├── pipeline.log              sample log output
│   └── README.md                 how to run Part 2
└── part3_machine_learning/       ← Part 3: ML, MLOps and responsible AI
    ├── src/                      models, clustering, neural network, MLflow, recommender, monitoring
    ├── run_all.py, recommend.py, api.py, api_demo.py
    ├── models/                   saved models + model_registry.json (versions)
    ├── mlflow.db, mlruns/        MLflow experiment logs
    ├── outputs/                  metrics, figures, monitoring dashboard
    └── README.md                 how to run Part 3
```

## Where to find each deliverable

| Part | Deliverable | Location |
|---|---|---|
| 1 | SQLite queries and database | `part1_data_analytics/sql/` |
| 1 | Statistical and probability analysis | `part1_data_analytics/sql/traffic_analysis.sql` (Tasks 2–3) and the final report |
| 1 | Power BI dashboard | `part1_data_analytics/powerbi/` |
| 1 | Data Analytics Insights Report | `reports/` – Part 1 section of the final report |
| 2 | Python scripts and mini-application | `part2_python/` |
| 2 | Generated figures and sample `pipeline.log` | `part2_python/figures/`, `part2_python/pipeline.log` |
| 2 | Written report (methodology and findings) | `reports/` – Part 2 section of the final report |
| 3 | ML models, scripts, MLflow logs | `part3_machine_learning/` |
| 3 | Deployment simulation | `part3_machine_learning/api.py`, `api_demo.py` |
| 3 | Recommendation engine | `part3_machine_learning/src/recommender.py`, `recommend.py` |
| 3 | Final capstone report | `reports/` |
| 3 | Bias and fairness report | `reports/` – Bias and fairness section of the final report |

## How to run

- **Part 1:** open `part1_data_analytics/sql/traffic.db` in DB Browser for SQLite, then
  *Execute SQL → Open SQL file →* `traffic_analysis.sql`. Open the `.pbix` in Power BI Desktop.
- **Part 2:** see `part2_python/README.md` (`python pipeline.py`).
- **Part 3:** see `part3_machine_learning/README.md` (`python run_all.py`).

Each Python part has its own `requirements.txt`; create a virtual environment inside that
folder and install from it before running.
