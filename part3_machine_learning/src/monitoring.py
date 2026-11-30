"""
monitoring.py - Task 6.4 (monitoring) and Task 6.5 (alerting).

Simulates the production model receiving new data month by month.

Reference data  : the training period (before 2018)
Production data : each month of 2018 is treated as a new batch
Simulated incidents (to prove the alerts work):
    * "Sensor fault"  - September 2018 temperatures shifted by +15 C
    * "Roadworks"     - September 2018 traffic reduced by 35% (lane closures)

Checks for every batch
----------------------
1. Prediction error drift:
   batch MAE compared with the baseline MAE recorded for the production model
   in the registry. ALERT if batch MAE > 1.3 x baseline.
2. Feature distribution drift (Population Stability Index, PSI):
   compares each batch with the SAME calendar month in the training data
   (so normal seasonal change - e.g. January being cold - is not flagged).
   PSI < 0.10 stable | 0.10-0.25 moderate | > 0.25 significant -> ALERT.
   Alerts use temp_c and traffic_volume. clouds_all is reported for information
   only, because it is stored as a few fixed codes whose usage changed over the
   years, which makes its PSI unreliable.

Status: PASS / Normal if every check passes, otherwise ALERT / Requires investigation.
Outputs: outputs/monitoring/monitoring_report.csv, monitoring_dashboard.html, a chart,
and a WARNING in the log for every ALERT.
"""

import html
import json
import logging
from datetime import datetime

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config, tracking  # noqa: E402
from src.supervised import REGRESSION_MODEL  # noqa: E402

logger = logging.getLogger(__name__)

DRIFT_FEATURES = ["temp_c", "clouds_all", "traffic_volume"]
# clouds_all is reported but NOT used for alerting: it is recorded as a few fixed codes
# (e.g. 1, 40, 75, 90) whose usage changed between years, which makes PSI unreliable.
ALERT_FEATURES = ["temp_c", "traffic_volume"]
MAE_ALERT_RATIO = 1.3
PSI_ALERT = 0.25
PSI_WATCH = 0.10


def population_stability_index(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """PSI = sum((cur% - ref%) * ln(cur% / ref%)) over quantile bins of the reference."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # feature has almost no variation (e.g. mostly zeros)
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.histogram(reference, edges)[0] / len(reference)
    cur_pct = np.histogram(current, edges)[0] / len(current)
    ref_pct, cur_pct = np.clip(ref_pct, 1e-4, None), np.clip(cur_pct, 1e-4, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def build_batches(test: pd.DataFrame) -> list:
    """Monthly 2018 batches plus two simulated incident batches."""
    batches = [(f"{period}", "Live data", group)
               for period, group in test.groupby(test["date_time"].dt.to_period("M"))]
    september = test[test["date_time"].dt.month == 9]

    faulty = september.copy()
    faulty["temp_c"] = faulty["temp_c"] + 15
    batches.append(("2018-09 (simulated)", "Sensor fault: temperature +15 C", faulty))

    roadworks = september.copy()
    roadworks["traffic_volume"] = (roadworks["traffic_volume"] * 0.65).round()
    batches.append(("2018-09 (simulated)", "Roadworks: traffic -35%", roadworks))
    return batches


def check_batch(name, scenario, batch, train, model, baseline_mae) -> dict:
    predictions = model.predict(batch[config.FEATURE_COLUMNS])
    mae = float(np.mean(np.abs(batch["traffic_volume"] - predictions)))
    mae_ratio = mae / baseline_mae

    month = int(batch["date_time"].dt.month.mode()[0])
    reference = train[train["month"] == month]
    psi = {f: population_stability_index(reference[f], batch[f]) for f in DRIFT_FEATURES}
    logger.debug("Batch %s: MAE %.1f, PSI %s", name, mae, {k: round(v, 3) for k, v in psi.items()})

    reasons = []
    if mae_ratio > MAE_ALERT_RATIO:
        reasons.append(f"prediction error {mae_ratio:.2f}x baseline")
    reasons += [f"{f} drift (PSI {v:.2f})" for f, v in psi.items()
                if f in ALERT_FEATURES and v > PSI_ALERT]
    status = "ALERT" if reasons else "PASS"

    row = {"batch": name, "scenario": scenario, "rows": len(batch), "mae": round(mae, 1),
           "baseline_mae": round(baseline_mae, 1), "mae_ratio": round(mae_ratio, 2),
           **{f"psi_{f}": round(v, 3) for f, v in psi.items()},
           "status": status,
           "details": "; ".join(reasons) if reasons else "All checks within thresholds"}
    if status == "ALERT":
        logger.warning("MONITORING ALERT for batch %s (%s): %s - requires investigation",
                       name, scenario, row["details"])
    else:
        logger.info("Monitoring PASS for batch %s: MAE %.0f (%.2fx baseline), max alerting PSI %.3f",
                    name, mae, mae_ratio, max(psi[f] for f in ALERT_FEATURES))
    return row


def write_dashboard(report: pd.DataFrame, model_label: str) -> None:
    """Self-contained HTML dashboard with a PASS/ALERT status for every batch."""
    overall = "ALERT" if (report["status"] == "ALERT").any() else "PASS"
    live = report[report["scenario"] == "Live data"]
    live_status = "ALERT" if (live["status"] == "ALERT").any() else "PASS"
    rows_html = []
    for _, r in report.iterrows():
        colour = "#c62828" if r["status"] == "ALERT" else "#2e7d32"
        label = "ALERT / Requires investigation" if r["status"] == "ALERT" else "PASS / Normal"
        rows_html.append(
            f"<tr><td>{html.escape(r['batch'])}</td><td>{html.escape(r['scenario'])}</td>"
            f"<td>{r['rows']:,}</td><td>{r['mae']:.0f}</td><td>{r['mae_ratio']:.2f}x</td>"
            f"<td>{r['psi_temp_c']:.3f}</td><td>{r['psi_clouds_all']:.3f}</td>"
            f"<td>{r['psi_traffic_volume']:.3f}</td>"
            f"<td><span class='badge' style='background:{colour}'>{label}</span></td>"
            f"<td>{html.escape(r['details'])}</td></tr>")
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Traffic model monitoring</title>
<style>
 body {{ font-family: Segoe UI, Arial, sans-serif; margin: 32px; color: #1d1d1d; }}
 h1 {{ margin-bottom: 4px; }} .muted {{ color: #666; }}
 .cards {{ display: flex; gap: 16px; margin: 20px 0; }}
 .card {{ border: 1px solid #ddd; border-radius: 8px; padding: 14px 18px; min-width: 200px; }}
 .card .value {{ font-size: 22px; font-weight: 700; }}
 table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
 th, td {{ border-bottom: 1px solid #e5e5e5; padding: 8px 10px; text-align: left; }}
 th {{ background: #f6f6f6; }}
 .badge {{ color: white; padding: 3px 8px; border-radius: 4px; font-size: 12px; white-space: nowrap; }}
</style></head><body>
<h1>Traffic volume model - monitoring dashboard</h1>
<p class="muted">Model: {html.escape(model_label)} &middot; Generated {datetime.now():%Y-%m-%d %H:%M}
 &middot; Reference: training data before 2018 (same calendar month)</p>
<div class="cards">
 <div class="card"><div class="muted">Live 2018 batches</div>
  <div class="value" style="color:{'#c62828' if live_status == 'ALERT' else '#2e7d32'}">{live_status}</div></div>
 <div class="card"><div class="muted">Including simulated incidents</div>
  <div class="value" style="color:{'#c62828' if overall == 'ALERT' else '#2e7d32'}">{overall}</div></div>
 <div class="card"><div class="muted">Batches with ALERT</div>
  <div class="value">{(report['status'] == 'ALERT').sum()} of {len(report)}</div></div>
</div>
<table><tr><th>Batch</th><th>Scenario</th><th>Rows</th><th>MAE</th><th>MAE vs baseline</th>
<th>PSI temp</th><th>PSI clouds (info only)</th><th>PSI traffic</th><th>Status</th><th>Details</th></tr>
{''.join(rows_html)}</table>
<p class="muted">Rules: ALERT if MAE &gt; {MAE_ALERT_RATIO}x baseline, or any feature PSI &gt; {PSI_ALERT}
 (PSI &lt; {PSI_WATCH} stable, {PSI_WATCH}-{PSI_ALERT} moderate, &gt; {PSI_ALERT} significant drift).
 Cloud-cover PSI is shown for information only: the column uses a few fixed codes whose usage changed
 between years, so it is not reliable for alerting.</p>
</body></html>"""
    path = config.OUTPUTS_DIR / "monitoring" / "monitoring_dashboard.html"
    path.write_text(page, encoding="utf-8")
    logger.info("Saved monitoring dashboard: %s", path)


def plot_monitoring(report: pd.DataFrame) -> str:
    labels = [b if s == "Live data" else ("Sim: sensor fault" if "Sensor" in s else "Sim: roadworks")
              for b, s in zip(report["batch"], report["scenario"])]
    max_psi = report[[f"psi_{f}" for f in ALERT_FEATURES]].max(axis=1)
    panels = [
        (report["mae_ratio"], MAE_ALERT_RATIO, f"Alert above {MAE_ALERT_RATIO}x",
         "Check 1: prediction error vs baseline", "Batch MAE / baseline MAE"),
        (max_psi, PSI_ALERT, f"Alert above PSI {PSI_ALERT}",
         "Check 2: feature drift (temperature, traffic)", "Largest PSI"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, (values, threshold, label, title, ylabel) in zip(axes, panels):
        colours = ["#c62828" if v > threshold else "#257de0" for v in values]
        ax.bar(labels, values, color=colours)
        ax.axhline(threshold, color="#555", linestyle="--", linewidth=1, label=label)
        ax.legend(frameon=False, loc="upper left", fontsize=9)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y", color="#e6e6e6")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Model monitoring by batch (red = threshold breached)", fontweight="bold")
    path = config.FIGURES_DIR / "task6_monitoring.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", path)
    return str(path)


def run(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    entry = next((e for e in tracking.load_registry()
                  if e["model_name"] == REGRESSION_MODEL and e["stage"] == "production"), None)
    if entry is None:
        raise FileNotFoundError("No production regression model found. Run the 'supervised' step first.")
    model = joblib.load(config.PROJECT_DIR / entry["model_path"])
    baseline_mae = entry["metrics"]["MAE"]
    model_label = f"{entry['algorithm']} v{entry['version']} (baseline MAE {baseline_mae:.0f})"
    logger.info("Monitoring production model %s", model_label)

    rows = [check_batch(name, scenario, batch, train, model, baseline_mae)
            for name, scenario, batch in build_batches(test)]
    report = pd.DataFrame(rows)

    out_dir = config.OUTPUTS_DIR / "monitoring"
    out_dir.mkdir(parents=True, exist_ok=True)
    report.to_csv(out_dir / "monitoring_report.csv", index=False)
    logger.info("Saved monitoring report: %s", out_dir / "monitoring_report.csv")
    write_dashboard(report, model_label)
    chart = plot_monitoring(report)

    live = report[report["scenario"] == "Live data"]
    simulated = report[report["scenario"] != "Live data"]
    summary = {"live_batches": len(live), "live_alerts": int((live["status"] == "ALERT").sum()),
               "simulated_alerts": int((simulated["status"] == "ALERT").sum())}
    (out_dir / "monitoring_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Monitoring summary: %d of %d live batches raised an ALERT; %d of 2 simulated incidents "
                "were detected", summary["live_alerts"], summary["live_batches"], summary["simulated_alerts"])
    tracking.log_run("model_monitoring", "monthly_drift_check",
                     {"model": model_label, "mae_alert_ratio": MAE_ALERT_RATIO, "psi_alert": PSI_ALERT},
                     {"live_alerts": summary["live_alerts"], "simulated_alerts": summary["simulated_alerts"],
                      "max_live_mae_ratio": float(live["mae_ratio"].max())},
                     tags={"task": "Task 6.4/6.5 - monitoring"}, artifacts=[chart])
    return report
