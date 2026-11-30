# Capstone Part 2 – Reproducible Traffic Analytics Pipeline

A Python pipeline that cleans, validates data of around 48000 lines of traffic data, produces Matplotlib
visualisations, and powers a small command-line app for querying traffic patterns.


## Project structure

```
capstone_part2/
├── pipeline.py              # Entry point: load → validate → clean → features → figures
├── feature_engineering.py   # Task 2: ML-ready features and the congestion target
├── visualizations.py        # Task 3: Matplotlib figures
├── cli_app/
│   ├── traffic_cli.py       # Task 4: command-line analytics app
│   └── cli.log              # CLI log (created when the app runs)
├── data/
│   ├── raw/                 # Metro_Interstate_Traffic_Volume.csv (input)
│   └── processed/           # traffic_clean.csv, traffic_features.csv (generated)
├── figures/                 # PNG charts (generated)
├── pipeline.log             # Sample log from a normal pipeline run
├── requirements.txt         # Python packages
├── .gitignore
└── README.md
```

## How to run

**1. Set up the environment** (once):

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

**2. Run the full pipeline:**

```bash
python pipeline.py              # normal run
python pipeline.py --debug      # also show DEBUG values (medians, thresholds, scaling stats)
```

The pipeline reads `data/raw/Metro_Interstate_Traffic_Volume.csv` and writes:

- `data/processed/traffic_clean.csv` (40,575 rows × 9 columns)
- `data/processed/traffic_features.csv` (40,575 rows × 46 columns)
- 5 figures in `figures/`
- `pipeline.log`

Use `--input <path>` to point at a different raw file.

**3. Use the command-line app** (after step 2):

```bash
python cli_app/traffic_cli.py lookup --datetime "2017-05-01 08:00"
python cli_app/traffic_cli.py peak --day-type weekday --top 5
python cli_app/traffic_cli.py compare
python cli_app/traffic_cli.py best-time --day Friday --start 7 --end 19
python cli_app/traffic_cli.py weather --condition Snow
python cli_app/traffic_cli.py weather          # all conditions
python cli_app/traffic_cli.py --help
```

| Command | What it answers |
|---|---|
| `lookup` | Traffic, congestion level and weather for one date and hour, compared with the typical value for that weekday and hour |
| `peak` | The busiest hours on weekdays, weekends or all days, with % of hours congested |
| `compare` | Weekday vs weekend average traffic, congestion rate and busiest hour |
| `best-time` | Recommended (quietest) and busiest hours to travel on a chosen day |
| `weather` | Traffic and congestion rate for one or all weather conditions |

## Pipeline steps (Task 1)

| Step | What happens | Result on the raw data |
|---|---|---|
| Load | `pd.read_csv` inside try/except for missing, unreadable, empty or malformed files | 48,204 rows × 9 columns |
| Validate schema | Checks all 9 expected columns exist before any processing | All present |
| Standardise categories | Trims spaces; `weather_main` in Title Case, `weather_description` in lower case (e.g. "Sky is Clear" → "sky is clear", "SQUALLS" → "squalls") | 1,730 values fixed |
| Parse dates | `date_time` parsed with a fixed format; unparseable rows dropped | 0 invalid |
| Numeric checks | Non-numeric values flagged; rows with missing or negative traffic dropped | 0 dropped |
| Exact duplicates | Rows identical in every column removed | 17 dropped |
| Duplicate timestamps | The raw data repeats an hour once per weather condition (same traffic count). One row per hour is kept (the first) so traffic is not counted several times | 7,612 dropped |
| Impossible values | Temperature outside 220–330 K (e.g. 0 K) and rainfall above 300 mm/h (e.g. 9,831 mm) are replaced with the **median of the same month**, using a loop over year-months | 10 temperatures, 1 rainfall imputed |
| Range checks | Snowfall ≥ 0, cloud cover 0–100 % | No issues |

## Features (Task 2)

- **Time:** `hour`, `day_of_week` (0 = Monday), `day_name`, `month`, `year`, `is_weekend`, `is_holiday` (the raw holiday label only marks midnight, so a loop spreads it to every hour of that date), `is_rush_hour` (weekdays 6–8 am and 3–5 pm, from Part 1).
- **Cyclical encodings:** `hour_sin/cos`, `day_of_week_sin/cos`, `month_sin/cos`, so that 23:00 sits next to 00:00 and December next to January.
- **Weather:** `temp_c`, one-hot `weather_*` columns (11), `has_rain`, `has_snow`, `is_precipitation`, `is_low_visibility`, `is_freezing`.
- **Scaled:** `temp_c_scaled` (z-score), `clouds_scaled` (min-max 0–1), `rain_log_scaled` (log1p, then min-max, because rainfall is heavily skewed).

### Congestion target logic

`congestion_level` is **data-driven**. The 25th, 50th and 75th percentiles of
`traffic_volume` in the cleaned data are used as cut-offs:

| Level | Rule | Cut-off on this data | Hours |
|---|---|---|---|
| Low | volume < Q1 | < 1,248 | 10,144 |
| Moderate | Q1 ≤ volume < Q2 | 1,248 – 3,426 | 10,137 |
| High | Q2 ≤ volume < Q3 | 3,427 – 4,951 | 10,142 |
| Very High | volume ≥ Q3 | ≥ 4,952 | 10,152 |

Because the cut-offs come from the data, the four classes are balanced, which suits
classification models in Part 3. `congestion_code` stores the same levels as 0–3.
`is_congested` keeps the Part 1 definition (volume > 5,500) for comparison.

## Figures (Task 3)

| File | Shows |
|---|---|
| `fig1_hourly_weekday_vs_weekend.png` | Average traffic by hour, weekdays vs weekends |
| `fig2_traffic_distribution.png` | Distribution of hourly traffic with quartile cut-offs |
| `fig3_traffic_by_weather.png` | Average traffic by weather condition |
| `fig4_traffic_by_temperature.png` | Average traffic by 5 °C temperature band |
| `fig5_congestion_heatmap.png` | % of hours congested by day of week and hour |

## Logging configuration

- Every module creates its own logger with `logging.getLogger(__name__)`. The root logger is never used directly for messages.
- **Handlers are configured only in the entry-point scripts:**
  - `pipeline.py` → `setup_logging()` writes to **both the console and `pipeline.log`** (overwritten on each run).
  - `cli_app/traffic_cli.py` → writes INFO and above to **`cli_app/cli.log`** (appended on each run) and shows WARNING and above on screen. Add `--verbose` to see INFO on screen too.
- **Format:** `timestamp | level | module | message`, e.g.
  `2026-11-28 14:22:05 | WARNING  | pipeline | Dropped 17 exact duplicate row(s) (reason: identical in every column)`
- **Levels used:**

| Level | Meaning in this project | Examples |
|---|---|---|
| DEBUG | Internal values useful for troubleshooting; shown **only** with `--debug` | Monthly medians used for imputation, quartile thresholds, z-score mean/std, min/max values |
| INFO | Normal milestones | File loaded (rows × columns), schema validated, each cleaning check, dataset shape before/after feature engineering, each figure saved (with path), CLI command and arguments |
| WARNING | Unexpected but recoverable changes to the data | Rows dropped, values standardised, values imputed (always with the number of rows and the reason) |
| ERROR | Something that stops the pipeline or a command | Missing input file, failed schema check, invalid CLI input (e.g. malformed date) |

- `print()` is used **only** in the CLI to show answers to the user. All status and progress messages use logging.

## Reproducibility

- Package versions are listed in `requirements.txt`.
- Generated files (`data/processed/`, `.venv/`) are excluded with `.gitignore` and can be recreated with `python pipeline.py`.
- The work was committed task by task (see `git log --oneline`).
