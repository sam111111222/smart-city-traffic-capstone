"""
unsupervised.py - Task 2: Unsupervised machine learning.

1. K-means clustering of traffic conditions
   Variables: hour (as sin/cos so 23:00 sits next to 00:00), weather severity
   (0 = clear/cloudy ... 3 = snow/storm), traffic volume and weekend flag.
   All are standardised first. k is chosen with the silhouette score within an
   interpretable range (k = 3..6), then each cluster is profiled and named from
   its typical time, day type, traffic level and weather.

2. Association rule mining
   Each hour becomes a "basket" of items: time-of-day band, day type, weather
   group and temperature band. Rules of the form {conditions} -> {congestion level}
   are mined with an Apriori-style search and ranked by lift.
       support    = share of all hours containing conditions AND outcome
       confidence = share of hours with the conditions that have the outcome
       lift       = confidence / overall share of the outcome
                    (lift > 1: the conditions make the outcome MORE likely)
"""

import logging
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import silhouette_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src import config, tracking  # noqa: E402

logger = logging.getLogger(__name__)

CLUSTER_FEATURES = ["hour_sin", "hour_cos", "weather_severity", "traffic_volume", "is_weekend"]
CLUSTER_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
                   "#6a4ce2", "#ec4647"]


# ---------------------------------------------------------------------------
# K-means
# ---------------------------------------------------------------------------
def choose_k(X: np.ndarray, k_range=range(3, 7), sample_size: int = 8000) -> int:
    """Pick k with the highest silhouette score (computed on a random sample for speed)."""
    rng = np.random.default_rng(config.RANDOM_STATE)
    sample = X[rng.choice(len(X), size=min(sample_size, len(X)), replace=False)]
    scores = {}
    for k in k_range:
        labels = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_STATE).fit_predict(sample)
        scores[k] = silhouette_score(sample, labels)
        logger.debug("K-means k = %d: silhouette = %.3f", k, scores[k])
    best_k = max(scores, key=scores.get)
    logger.info("Silhouette scores: %s -> chose k = %d",
                {k: round(v, 3) for k, v in scores.items()}, best_k)
    return best_k, scores


def name_cluster(row: pd.Series) -> str:
    """Build a plain-language name from a cluster's average profile."""
    hour = row["typical_hour"]
    if hour < 5 or hour >= 22:
        time = "Night"
    elif hour < 10:
        time = "Morning"
    elif hour < 15:
        time = "Midday"
    elif hour < 19:
        time = "Afternoon"
    else:
        time = "Evening"

    if row["pct_weekend"] >= 70:
        day = "weekend"
    elif row["pct_weekend"] <= 30:
        day = "weekday"
    else:
        day = "mixed-day"

    if row["avg_volume"] < 2000:
        traffic = "light traffic"
    elif row["avg_volume"] < 4000:
        traffic = "moderate traffic"
    elif row["pct_congested"] >= 35:
        traffic = "heavy, often congested"
    else:
        traffic = "busy traffic"

    weather = ", adverse weather" if row["pct_severe_weather"] >= 25 else ""
    return f"{time} {day}, {traffic}{weather}"


def run_kmeans(df: pd.DataFrame) -> pd.DataFrame:
    X = StandardScaler().fit_transform(df[CLUSTER_FEATURES])
    k, scores = choose_k(X)
    model = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_STATE)
    df = df.assign(cluster=model.fit_predict(X))

    # Circular mean of the hour (so a cluster around midnight is not averaged to midday)
    def typical_hour(group):
        angle = np.arctan2(group["hour_sin"].mean(), group["hour_cos"].mean())
        return round(((angle % (2 * np.pi)) * 24 / (2 * np.pi)) % 24, 1)

    profiles = df.groupby("cluster").apply(lambda g: pd.Series({
        "hours": len(g),
        "share_of_hours_pct": 100 * len(g) / len(df),
        "typical_hour": typical_hour(g),
        "avg_volume": g["traffic_volume"].mean(),
        "pct_weekend": 100 * g["is_weekend"].mean(),
        "avg_weather_severity": g["weather_severity"].mean(),
        "pct_severe_weather": 100 * (g["weather_severity"] == 3).mean(),
        "pct_congested": 100 * (g["traffic_volume"] > 5500).mean(),
    }), include_groups=False).round(1)
    profiles["cluster_name"] = profiles.apply(name_cluster, axis=1)
    profiles = profiles.sort_values("avg_volume")

    for cid, p in profiles.iterrows():
        logger.info("Cluster %d '%s': %d hours, typical hour %.1f, avg volume %.0f, "
                    "%.0f%% weekend, %.0f%% severe weather, %.0f%% congested", cid,
                    p["cluster_name"], p["hours"], p["typical_hour"], p["avg_volume"],
                    p["pct_weekend"], p["pct_severe_weather"], p["pct_congested"])

    _save_csv(profiles.reset_index(), "kmeans_cluster_profiles.csv")
    _plot_clusters(df, profiles)
    _plot_silhouette(scores, k)
    tracking.log_run("unsupervised_learning", f"kmeans_k{k}",
                     {"algorithm": "KMeans", "k": k, "features": ",".join(CLUSTER_FEATURES)},
                     {"silhouette": scores[k], "inertia": model.inertia_},
                     tags={"task": "Task 2 - clustering"})
    return profiles


def _plot_clusters(df: pd.DataFrame, profiles: pd.DataFrame) -> None:
    sample = df.sample(n=min(6000, len(df)), random_state=config.RANDOM_STATE)
    jitter = np.random.default_rng(1).uniform(-0.35, 0.35, len(sample))
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for i, (cid, p) in enumerate(profiles.iterrows()):
        part = sample[sample["cluster"] == cid]
        ax.scatter(part["hour"] + jitter[sample["cluster"].to_numpy() == cid], part["traffic_volume"],
                   s=6, alpha=0.45, color=CLUSTER_COLOURS[i % len(CLUSTER_COLOURS)],
                   label=f"{p['cluster_name']} ({p['share_of_hours_pct']:.0f}%)")
    ax.set_title("K-means clusters of traffic conditions (sample of 6,000 hours)", fontweight="bold")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Vehicles per hour")
    ax.set_xticks(range(24))
    ax.grid(color="#e6e6e6")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(markerscale=3, frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1, 1))
    _save_fig(fig, "task2_kmeans_clusters.png")


def _plot_silhouette(scores: dict, best_k: int) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(list(scores), list(scores.values()), marker="o", color="#257de0", linewidth=2)
    ax.scatter([best_k], [scores[best_k]], s=120, color="#f47230", zorder=3, label=f"Chosen k = {best_k}")
    ax.set_title("Choosing k: silhouette score", fontweight="bold")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Silhouette score (higher = better separated)")
    ax.grid(color="#e6e6e6")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    _save_fig(fig, "task2_silhouette.png")


# ---------------------------------------------------------------------------
# Association rules
# ---------------------------------------------------------------------------
def make_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Discretise each hour into categorical items (one-hot 'basket' table)."""
    time_band = pd.cut(df["hour"], bins=[-1, 5, 9, 14, 18, 23],
                       labels=["Night (0-5)", "Morning (6-9)", "Midday (10-14)",
                               "Afternoon (15-18)", "Evening (19-23)"])
    day_type = np.where(df["is_holiday"] == 1, "Holiday",
                        np.where(df["is_weekend"] == 1, "Weekend", "Weekday"))
    weather_group = df["weather_main"].map({
        "Clear": "Clear", "Clouds": "Cloudy", "Rain": "Wet", "Drizzle": "Wet",
        "Thunderstorm": "Storm/Snow", "Snow": "Storm/Snow", "Squall": "Storm/Snow",
        "Fog": "Low visibility", "Mist": "Low visibility", "Haze": "Low visibility",
        "Smoke": "Low visibility"})
    temp_band = pd.cut(df["temp_c"], bins=[-100, 0, 10, 20, 100],
                       labels=["Freezing", "Cold", "Mild", "Warm"])

    items = pd.DataFrame({
        "time": "Time=" + time_band.astype(str),
        "day": "Day=" + pd.Series(day_type, index=df.index),
        "weather": "Weather=" + weather_group.astype(str),
        "temp": "Temp=" + temp_band.astype(str),
        "congestion": "Congestion=" + df["congestion_category"].astype(str),
    })
    return pd.get_dummies(items, prefix="", prefix_sep="").astype(bool)


def mine_rules(baskets: pd.DataFrame, min_support: float = 0.01, min_confidence: float = 0.5,
               max_conditions: int = 3) -> pd.DataFrame:
    """Apriori-style search for rules {conditions} -> {congestion level}."""
    n = len(baskets)
    outcomes = [c for c in baskets.columns if c.startswith("Congestion=")]
    conditions = [c for c in baskets.columns if not c.startswith("Congestion=")]

    # Level 1: keep only conditions that are frequent enough (Apriori pruning)
    frequent = [(c,) for c in conditions if baskets[c].mean() >= min_support]
    all_frequent = list(frequent)
    for size in range(2, max_conditions + 1):
        candidates = {tuple(sorted(set(a) | set(b))) for a, b in combinations(frequent, 2)
                      if len(set(a) | set(b)) == size}
        # an itemset can't combine two values of the same variable (e.g. two time bands)
        candidates = [c for c in candidates if len({i.split("=")[0] for i in c}) == size]
        frequent = [c for c in candidates if baskets[list(c)].all(axis=1).mean() >= min_support]
        all_frequent.extend(frequent)
        logger.debug("Apriori level %d: %d frequent condition sets", size, len(frequent))

    rules = []
    for itemset in all_frequent:
        has_conditions = baskets[list(itemset)].all(axis=1)
        condition_support = has_conditions.mean()
        for outcome in outcomes:
            both = (has_conditions & baskets[outcome]).mean()
            if both < min_support:
                continue
            confidence = both / condition_support
            if confidence < min_confidence:
                continue
            rules.append({"conditions": " AND ".join(itemset), "outcome": outcome,
                          "support": both, "confidence": confidence,
                          "lift": confidence / baskets[outcome].mean(),
                          "n_hours": int(round(both * n))})
    table = pd.DataFrame(rules).sort_values(["lift", "confidence"], ascending=False)
    logger.info("Association rules: %d rules found (min support %.2f, min confidence %.2f)",
                len(table), min_support, min_confidence)
    return table


def explain_rule(rule: pd.Series) -> str:
    """Plain-language sentence for one rule."""
    phrases = []
    for item in rule["conditions"].split(" AND "):
        variable, value = item.split("=", 1)
        if variable == "Day":
            phrases.append({"Weekday": "on a weekday", "Weekend": "at the weekend",
                            "Holiday": "on a public holiday"}[value])
        elif variable == "Time":
            phrases.append({"Night (0-5)": "at night (00:00-05:59)",
                            "Morning (6-9)": "in the morning (06:00-09:59)",
                            "Midday (10-14)": "around midday (10:00-14:59)",
                            "Afternoon (15-18)": "in the afternoon (15:00-18:59)",
                            "Evening (19-23)": "in the evening (19:00-23:59)"}[value])
        elif variable == "Weather":
            phrases.append(f"in {value.lower()} weather" if value != "Storm/Snow"
                           else "in snow or storms")
        elif variable == "Temp":
            phrases.append(f"when it is {value.lower()}")
    level = rule["outcome"].split("=")[1].lower()
    return (f"{' '.join(phrases).capitalize()}, congestion is {level} {rule['confidence']:.0%} "
            f"of the time - {rule['lift']:.1f} times more likely than for a random hour.")


def run_association_rules(df: pd.DataFrame) -> pd.DataFrame:
    baskets = make_transactions(df)
    logger.info("Built %d transactions with %d possible items", len(baskets), baskets.shape[1])
    rules = mine_rules(baskets)
    rules["plain_language"] = rules.apply(explain_rule, axis=1)

    top = rules.head(10)
    for _, rule in top.iterrows():
        logger.info("Rule (lift %.2f, confidence %.0f%%): %s -> %s", rule["lift"],
                    100 * rule["confidence"], rule["conditions"], rule["outcome"])
    severe = rules[rules["outcome"] == "Congestion=Severe"].head(5)
    for _, rule in severe.iterrows():
        logger.info("Top rule for SEVERE congestion (lift %.2f): %s", rule["lift"],
                    rule["plain_language"])
    _save_csv(rules.round(4), "association_rules_all.csv")
    _save_csv(top.round(4), "association_rules_top10.csv")
    _save_csv(severe.round(4), "association_rules_top5_severe.csv")
    tracking.log_run("unsupervised_learning", "association_rules",
                     {"algorithm": "Apriori-style", "min_support": 0.01, "min_confidence": 0.5},
                     {"n_rules": len(rules), "top_lift": float(top["lift"].max())},
                     tags={"task": "Task 2 - association rules"})
    return rules


# ---------------------------------------------------------------------------
def _save_csv(table: pd.DataFrame, filename: str) -> None:
    path = config.OUTPUTS_DIR / "unsupervised" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    logger.info("Saved table: %s", path)


def _save_fig(fig, filename: str) -> None:
    path = config.FIGURES_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", path)


def run(df: pd.DataFrame) -> dict:
    profiles = run_kmeans(df)
    rules = run_association_rules(df)
    return {"clusters": profiles, "rules": rules}
