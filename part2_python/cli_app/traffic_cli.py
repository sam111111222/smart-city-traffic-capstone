"""
traffic_cli.py - Task 4: Mini traffic analytics command-line application.

Answers questions about the processed I-94 traffic data
(data/processed/traffic_features.csv, created by pipeline.py).

Commands
--------
  lookup    --datetime "YYYY-MM-DD HH:MM"   Traffic and weather for one hour
  peak      [--day-type weekday|weekend|all] [--top N]
                                             Busiest hours of the day on average
  compare                                    Weekday vs weekend traffic
  best-time --day Monday [--start 6] [--end 20]
                                             Quietest hours to travel on a given day
  weather   [--condition Snow]               Traffic and congestion by weather condition

Examples
--------
  python cli_app/traffic_cli.py lookup --datetime "2017-05-01 08:00"
  python cli_app/traffic_cli.py peak --day-type weekday --top 5
  python cli_app/traffic_cli.py compare
  python cli_app/traffic_cli.py best-time --day Friday --start 7 --end 19
  python cli_app/traffic_cli.py weather --condition Snow

Logging: every command and its arguments is logged at INFO level to
cli_app/cli.log. Invalid input is logged as a clear ERROR (no raw traceback).
print() is used only for the answers shown to the user.
"""

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

APP_DIR = Path(__file__).resolve().parent
DATA_FILE = APP_DIR.parent / "data" / "processed" / "traffic_features.csv"
LOG_FILE = APP_DIR / "cli.log"
DATETIME_FORMAT = "%Y-%m-%d %H:%M"
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
CONGESTION_THRESHOLD = 5500


class InvalidInputError(ValueError):
    """Raised when the user gives an argument the app cannot use."""


# ---------------------------------------------------------------------------
# Logging (this script is an entry point, so it configures its own handlers)
# ---------------------------------------------------------------------------
def setup_logging(verbose: bool = False) -> None:
    """Log INFO+ to cli.log; show WARNING+ on screen (INFO+ with --verbose)."""
    formatter = logging.Formatter("%(asctime)s | %(levelname)-8s | %(module)s | %(message)s",
                                  datefmt="%Y-%m-%d %H:%M:%S")
    file_handler = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(logging.INFO if verbose else logging.WARNING)
    console_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    root.addHandler(file_handler)
    root.addHandler(console_handler)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_data(path: Path = DATA_FILE) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Processed data not found at {path}. Run 'python pipeline.py' first.")
    df = pd.read_csv(path, parse_dates=["date_time"])
    logger.info("Loaded processed data: %d rows, %d columns", df.shape[0], df.shape[1])
    return df


def parse_user_datetime(text: str) -> datetime:
    try:
        return datetime.strptime(text.strip(), DATETIME_FORMAT)
    except ValueError:
        raise InvalidInputError(
            f"Invalid date/time '{text}'. Use the format YYYY-MM-DD HH:MM, e.g. 2017-05-01 08:00"
        ) from None


def parse_day(text: str) -> str:
    day = text.strip().title()
    if day not in DAY_NAMES:
        raise InvalidInputError(f"Invalid day '{text}'. Choose one of: {', '.join(DAY_NAMES)}")
    return day


def check_hour_range(start: int, end: int) -> None:
    if not (0 <= start <= 23 and 0 <= end <= 23 and start <= end):
        raise InvalidInputError(f"Invalid hour range {start}-{end}. Use hours 0-23 with start <= end.")


def level_for(volume: float) -> str:
    return "congested" if volume > CONGESTION_THRESHOLD else "not congested"


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def cmd_lookup(df: pd.DataFrame, args: argparse.Namespace) -> None:
    when = parse_user_datetime(args.datetime)
    if when.minute != 0:
        logger.warning("Minutes ignored: data is hourly, using %s", when.strftime("%Y-%m-%d %H:00"))
        when = when.replace(minute=0)

    row = df[df["date_time"] == pd.Timestamp(when)]
    if row.empty:
        raise InvalidInputError(
            f"No record for {when:%Y-%m-%d %H:00}. Data covers "
            f"{df['date_time'].min():%Y-%m-%d} to {df['date_time'].max():%Y-%m-%d}, "
            "with a gap from Aug 2014 to Jun 2015.")

    r = row.iloc[0]
    typical = df.loc[(df["hour"] == r["hour"]) & (df["day_of_week"] == r["day_of_week"]),
                     "traffic_volume"].mean()
    print(f"\nTraffic on {when:%A %d %B %Y, %H:00}")
    print(f"  Volume:           {r['traffic_volume']:,} vehicles ({level_for(r['traffic_volume'])})")
    print(f"  Congestion level: {r['congestion_level']}")
    print(f"  Typical for a {r['day_name']} at {int(r['hour'])}:00: {typical:,.0f} vehicles")
    print(f"  Weather:          {r['weather_main']} ({r['weather_description']}), {r['temp_c']:.1f} C")
    if r["is_holiday"] == 1:
        print("  Note: this date is a public holiday")


def cmd_peak(df: pd.DataFrame, args: argparse.Namespace) -> None:
    if args.top < 1 or args.top > 24:
        raise InvalidInputError(f"Invalid --top {args.top}. Choose a number from 1 to 24.")
    subset = {"weekday": df[df["is_weekend"] == 0],
              "weekend": df[df["is_weekend"] == 1],
              "all": df}[args.day_type]

    hourly = subset.groupby("hour")["traffic_volume"].agg(
        avg="mean", congested=lambda s: (s > CONGESTION_THRESHOLD).mean() * 100)
    top = hourly.sort_values("avg", ascending=False).head(args.top)

    label = {"weekday": "weekdays", "weekend": "weekends", "all": "all days"}[args.day_type]
    print(f"\nTop {args.top} busiest hours ({label})")
    print(f"  {'Hour':<8}{'Avg vehicles':>14}{'% congested':>14}")
    for hour, row in top.iterrows():
        print(f"  {hour:02d}:00   {row['avg']:>12,.0f}{row['congested']:>13.0f}%")


def cmd_compare(df: pd.DataFrame, args: argparse.Namespace) -> None:
    print("\nWeekday vs weekend traffic")
    print(f"  {'':<22}{'Weekday':>10}{'Weekend':>10}")
    groups = {name: df[df["is_weekend"] == flag] for name, flag in [("Weekday", 0), ("Weekend", 1)]}
    avg = {n: g["traffic_volume"].mean() for n, g in groups.items()}
    cong = {n: (g["traffic_volume"] > CONGESTION_THRESHOLD).mean() * 100 for n, g in groups.items()}
    peak = {n: g.groupby("hour")["traffic_volume"].mean().idxmax() for n, g in groups.items()}
    print(f"  {'Average vehicles/hour':<22}{avg['Weekday']:>10,.0f}{avg['Weekend']:>10,.0f}")
    print(f"  {'% of hours congested':<22}{cong['Weekday']:>9.1f}%{cong['Weekend']:>9.1f}%")
    print(f"  {'Busiest hour':<22}{peak['Weekday']:>7}:00{peak['Weekend']:>7}:00")
    diff = (avg["Weekday"] - avg["Weekend"]) / avg["Weekday"] * 100
    print(f"\n  Weekend traffic is {diff:.0f}% lower than weekday traffic on average.")


def cmd_best_time(df: pd.DataFrame, args: argparse.Namespace) -> None:
    day = parse_day(args.day)
    check_hour_range(args.start, args.end)
    window = df[(df["day_name"] == day) & df["hour"].between(args.start, args.end)]
    hourly = window.groupby("hour")["traffic_volume"].agg(
        avg="mean", congested=lambda s: (s > CONGESTION_THRESHOLD).mean() * 100)

    best = hourly.sort_values("avg").head(3)
    worst = hourly.sort_values("avg", ascending=False).head(3)
    print(f"\nRecommended travel times on {day} between {args.start}:00 and {args.end}:00")
    print("  Quietest hours (recommended):")
    for hour, row in best.iterrows():
        print(f"    {hour:02d}:00  avg {row['avg']:,.0f} vehicles, congested {row['congested']:.0f}% of the time")
    print("  Busiest hours (avoid if possible):")
    for hour, row in worst.iterrows():
        print(f"    {hour:02d}:00  avg {row['avg']:,.0f} vehicles, congested {row['congested']:.0f}% of the time")


def cmd_weather(df: pd.DataFrame, args: argparse.Namespace) -> None:
    stats = df.groupby("weather_main")["traffic_volume"].agg(
        hours="count", avg="mean", congested=lambda s: (s > CONGESTION_THRESHOLD).mean() * 100)

    if args.condition:
        condition = args.condition.strip().title()
        if condition not in stats.index:
            raise InvalidInputError(f"Unknown weather condition '{args.condition}'. "
                                    f"Choose one of: {', '.join(stats.index)}")
        row = stats.loc[condition]
        subset = df[df["weather_main"] == condition]
        overall = df["traffic_volume"].mean()
        print(f"\nTraffic during {condition}")
        print(f"  Hours recorded:        {int(row['hours']):,}")
        print(f"  Average vehicles/hour: {row['avg']:,.0f} (overall average {overall:,.0f})")
        print(f"  % of hours congested:  {row['congested']:.1f}%")
        print(f"  Average temperature:   {subset['temp_c'].mean():.1f} C")
        if row["hours"] < 100:
            print("  Warning: fewer than 100 hours of data, so treat this average with caution.")
    else:
        print("\nTraffic by weather condition")
        print(f"  {'Condition':<14}{'Hours':>8}{'Avg vehicles':>14}{'% congested':>14}")
        for name, row in stats.sort_values("avg", ascending=False).iterrows():
            print(f"  {name:<14}{int(row['hours']):>8,}{row['avg']:>14,.0f}{row['congested']:>13.1f}%")


# ---------------------------------------------------------------------------
# Argument parsing and entry point
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Query the processed I-94 traffic data.")
    parser.add_argument("--verbose", action="store_true", help="Also show INFO logs on screen")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("lookup", help="Traffic and weather for a specific date and hour")
    p.add_argument("--datetime", required=True, help='e.g. "2017-05-01 08:00"')
    p.set_defaults(func=cmd_lookup)

    p = sub.add_parser("peak", help="Busiest hours of the day")
    p.add_argument("--day-type", choices=["weekday", "weekend", "all"], default="weekday")
    p.add_argument("--top", type=int, default=5, help="How many hours to show (1-24)")
    p.set_defaults(func=cmd_peak)

    p = sub.add_parser("compare", help="Compare weekday and weekend traffic")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("best-time", help="Recommended (quietest) travel hours for a day")
    p.add_argument("--day", required=True, help="e.g. Monday")
    p.add_argument("--start", type=int, default=6, help="Earliest hour (0-23)")
    p.add_argument("--end", type=int, default=20, help="Latest hour (0-23)")
    p.set_defaults(func=cmd_best_time)

    p = sub.add_parser("weather", help="Traffic by weather condition")
    p.add_argument("--condition", help="e.g. Snow (leave out to list all)")
    p.set_defaults(func=cmd_weather)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    setup_logging(verbose=args.verbose)

    arguments = {k: v for k, v in vars(args).items() if k not in ("func", "command", "verbose")}
    logger.info("Command invoked: %s, arguments: %s", args.command, arguments)
    try:
        df = load_data()
        args.func(df, args)
    except InvalidInputError as error:
        logger.error("Invalid input for '%s': %s", args.command, error)
        return 2
    except FileNotFoundError as error:
        logger.error("%s", error)
        return 1
    except Exception:  # last-resort safety net: log details to file, short message on screen
        logger.error("Unexpected error while running '%s'", args.command, exc_info=True)
        return 1
    logger.info("Command '%s' completed successfully", args.command)
    return 0


if __name__ == "__main__":
    sys.exit(main())
