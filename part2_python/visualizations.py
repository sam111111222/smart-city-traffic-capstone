"""
visualizations.py - Task 3: Matplotlib charts that reveal traffic patterns.

Figures saved to figures/
-------------------------
1. fig1_hourly_weekday_vs_weekend.png  - average traffic by hour, weekdays vs weekends
2. fig2_traffic_distribution.png       - histogram of hourly traffic with quartile cut-offs
3. fig3_traffic_by_weather.png         - average traffic by weather condition
4. fig4_traffic_by_temperature.png     - average traffic by 5 degree Celsius temperature band
5. fig5_congestion_heatmap.png         - % of hours congested, by hour and day of week

Every saved figure is logged at INFO level with its file path.
This module does not configure logging; it only uses logging.getLogger(__name__).
"""

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only (no pop-up windows)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

logger = logging.getLogger(__name__)

# Consistent colours (blue and orange are colour-blind safe as a pair)
BLUE = "#257de0"
ORANGE = "#f47230"
GREY = "#666666"
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

plt.rcParams.update({
    "figure.dpi": 110,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.titleweight": "bold",
    "axes.titlesize": 13,
    "axes.labelcolor": "#333333",
    "xtick.color": "#555555",
    "ytick.color": "#555555",
})


def _save(fig: plt.Figure, path: Path) -> Path:
    """Save a figure, close it, and log the file path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", path)
    return path


def plot_hourly_weekday_vs_weekend(df: pd.DataFrame, out_dir: Path) -> Path:
    """Average traffic for each hour of the day, weekdays vs weekends."""
    hourly = df.groupby(["is_weekend", "hour"])["traffic_volume"].mean().unstack(level=0)
    logger.debug("Hourly averages (weekday peak %.0f at %d:00, weekend peak %.0f at %d:00)",
                 hourly[0].max(), hourly[0].idxmax(), hourly[1].max(), hourly[1].idxmax())

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(hourly.index, hourly[0], color=BLUE, linewidth=2.2, marker="o", markersize=4,
            label="Weekday")
    ax.plot(hourly.index, hourly[1], color=ORANGE, linewidth=2.2, marker="o", markersize=4,
            label="Weekend")
    ax.axhline(5500, color=GREY, linestyle="--", linewidth=1)
    ax.text(0.2, 5600, "Congestion threshold (5,500)", color=GREY, fontsize=9)

    for col, name, color in [(0, "Weekday", BLUE), (1, "Weekend", ORANGE)]:
        peak_hour = int(hourly[col].idxmax())
        ax.annotate(f"{name} peak\n{hourly[col].max():,.0f} at {peak_hour}:00",
                    xy=(peak_hour, hourly[col].max()),
                    xytext=((peak_hour + 1.2, hourly[col].max() + 350) if col == 0
                            else (peak_hour - 1.5, hourly[col].max() - 1300)),
                    fontsize=9, color="#333333",
                    arrowprops={"arrowstyle": "-", "color": color, "lw": 1})

    ax.set_title("Weekdays have two rush-hour peaks; weekends do not")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Average vehicles per hour")
    ax.set_xticks(range(0, 24))
    ax.set_ylim(0, 7000)
    ax.legend(frameon=False, loc="upper left")
    return _save(fig, out_dir / "fig1_hourly_weekday_vs_weekend.png")


def plot_traffic_distribution(df: pd.DataFrame, out_dir: Path) -> Path:
    """Histogram of hourly traffic volume with the quartile cut-offs used for the target."""
    volumes = df["traffic_volume"].to_numpy()
    q1, q2, q3 = np.percentile(volumes, [25, 50, 75])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(volumes, bins=60, color=BLUE, edgecolor="white", linewidth=0.5)
    for value, label in [(q1, "Q1"), (q2, "Median"), (q3, "Q3")]:
        ax.axvline(value, color=GREY, linestyle="--", linewidth=1)
        ax.text(value + 60, ax.get_ylim()[1] * 0.93, f"{label}\n{value:,.0f}",
                fontsize=9, color="#333333")

    ax.set_title("Traffic volume is bimodal: quiet nights and busy days")
    ax.set_xlabel("Vehicles per hour")
    ax.set_ylabel("Number of hours")
    return _save(fig, out_dir / "fig2_traffic_distribution.png")


def plot_traffic_by_weather(df: pd.DataFrame, out_dir: Path, min_hours: int = 100) -> Path:
    """Average traffic per weather condition (conditions with few hours are greyed out)."""
    stats = (df.groupby("weather_main")["traffic_volume"]
               .agg(["mean", "count"]).sort_values("mean"))
    logger.debug("Weather conditions with fewer than %d hours: %s",
                 min_hours, stats[stats["count"] < min_hours].index.tolist())

    colors = [BLUE if n >= min_hours else "#bbbbbb" for n in stats["count"]]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.barh(stats.index, stats["mean"], color=colors, height=0.65)
    for bar, (mean, count) in zip(bars, stats.itertuples(index=False)):
        ax.text(bar.get_width() + 40, bar.get_y() + bar.get_height() / 2,
                f"{mean:,.0f}  (n={count:,})", va="center", fontsize=9, color="#333333")

    ax.set_title("Weather changes average traffic only modestly")
    ax.set_xlabel("Average vehicles per hour")
    ax.set_xlim(0, stats["mean"].max() * 1.25)
    ax.grid(axis="y", visible=False)
    ax.text(0, -0.2, f"Grey bars: fewer than {min_hours} hours of data (unreliable average)",
            transform=ax.transAxes, fontsize=9, color=GREY)
    return _save(fig, out_dir / "fig3_traffic_by_weather.png")


def plot_traffic_by_temperature(df: pd.DataFrame, out_dir: Path, min_hours: int = 100) -> Path:
    """Average traffic in 5 degree Celsius temperature bands."""
    bands = (np.floor(df["temp_c"] / 5) * 5).astype(int)
    stats = df.groupby(bands)["traffic_volume"].agg(["mean", "count"])
    stats = stats[stats["count"] >= min_hours]
    logger.debug("Temperature bands kept (>= %d hours): %s", min_hours, stats.index.tolist())

    labels = [f"{b} to {b + 5}" for b in stats.index]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(labels, stats["mean"], color=BLUE, width=0.7)
    for i, (mean, count) in enumerate(stats.itertuples(index=False)):
        ax.text(i, mean + 60, f"{mean:,.0f}", ha="center", fontsize=8.5, color="#333333")

    ax.set_title("Traffic is flat from -20 to 20 \u00b0C and rises above 25 \u00b0C (summer afternoons)")
    ax.set_xlabel("Temperature band (\u00b0C)")
    ax.set_ylabel("Average vehicles per hour")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="x", visible=False)
    return _save(fig, out_dir / "fig4_traffic_by_temperature.png")


def plot_congestion_heatmap(df: pd.DataFrame, out_dir: Path) -> Path:
    """Share of hours congested (> 5,500 vehicles) for each day-of-week x hour."""
    table = (df.pivot_table(index="day_name", columns="hour", values="is_congested",
                            aggfunc="mean") * 100).reindex(DAY_ORDER)

    fig, ax = plt.subplots(figsize=(12, 4.5))
    image = ax.imshow(table.to_numpy(), cmap="Blues", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(24))
    ax.set_xticklabels(range(24))
    ax.set_yticks(range(7))
    ax.set_yticklabels(DAY_ORDER)
    ax.grid(False)
    for row in range(table.shape[0]):
        for col in range(table.shape[1]):
            value = table.iat[row, col]
            if value >= 50:  # label only the hot cells to keep it readable
                ax.text(col, row, f"{value:.0f}", ha="center", va="center",
                        fontsize=8, color="white")

    colorbar = fig.colorbar(image, ax=ax, pad=0.01)
    colorbar.set_label("% of hours congested")
    ax.set_title("Congestion is concentrated at 6-8 am and 3-5 pm on weekdays")
    ax.set_xlabel("Hour of day")
    return _save(fig, out_dir / "fig5_congestion_heatmap.png")


def create_all_figures(df: pd.DataFrame, out_dir: Path) -> list:
    """Create every figure. A failure in one chart is logged and the rest still run."""
    logger.info("Creating figures in %s", out_dir)
    plot_functions = [
        plot_hourly_weekday_vs_weekend,
        plot_traffic_distribution,
        plot_traffic_by_weather,
        plot_traffic_by_temperature,
        plot_congestion_heatmap,
    ]
    saved = []
    for plot_function in plot_functions:
        try:
            saved.append(plot_function(df, out_dir))
        except (KeyError, ValueError, OSError):
            logger.error("Could not create figure with %s", plot_function.__name__, exc_info=True)
    logger.info("Figures finished: %d of %d saved", len(saved), len(plot_functions))
    return saved
