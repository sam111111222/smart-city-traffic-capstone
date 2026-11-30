"""
run_all.py - Entry point for Capstone Part 3.

Runs every modelling task in order and writes a log to logs/run_all.log.

Usage
-----
    python run_all.py                          # run everything
    python run_all.py --steps prepare supervised   # run only some steps
    python run_all.py --debug                  # include DEBUG values in the log

Steps (in order)
----------------
    prepare       Build the modelling dataset (cleaning + features + proxy label)
    supervised    Task 1   - regression and classification models
    unsupervised  Task 2   - K-means clustering and association rules
    deep          Task 3   - neural network + SHAP / permutation explainability
    recommend     Task 5   - example travel-time recommendations
    monitoring    Task 6.4/6.5 - drift monitoring with PASS / ALERT status
"""

import argparse
import logging
import sys

from src import config

logger = logging.getLogger(__name__)

ALL_STEPS = ["prepare", "supervised", "unsupervised", "deep", "recommend", "monitoring"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Part 3 machine learning pipeline.")
    parser.add_argument("--steps", nargs="+", choices=ALL_STEPS, default=ALL_STEPS,
                        help="Which steps to run (default: all)")
    parser.add_argument("--debug", action="store_true", help="Show DEBUG-level messages")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    log_file = config.setup_logging("run_all", debug=args.debug)
    logger.info("=== Part 3 pipeline started (steps: %s) ===", ", ".join(args.steps))

    # Imports happen here so logging is configured before any module logs anything
    from src import data_prep

    try:
        if "prepare" in args.steps:
            df = data_prep.build_dataset(save=True)
        else:
            df = data_prep.load_dataset()
        train, test = data_prep.train_test_split_by_time(df)

        if "supervised" in args.steps:
            from src import supervised
            logger.info("--- Task 1: supervised models ---")
            supervised.run(train, test)

        if "unsupervised" in args.steps:
            from src import unsupervised
            logger.info("--- Task 2: unsupervised learning ---")
            unsupervised.run(df)

        if "deep" in args.steps:
            from src import deep_learning
            logger.info("--- Task 3: neural network and explainability ---")
            deep_learning.run(train, test)

        if "recommend" in args.steps:
            from src import recommender
            logger.info("--- Task 5: travel recommendations ---")
            recommender.run_examples(df)

        if "monitoring" in args.steps:
            from src import monitoring
            logger.info("--- Task 6.4/6.5: monitoring and alerting ---")
            monitoring.run(train, test)

    except FileNotFoundError:
        logger.error("Pipeline stopped: a required file is missing", exc_info=True)
        return 1
    except Exception:  # last-resort safety net so the user never sees a raw crash
        logger.error("Pipeline stopped: unexpected error", exc_info=True)
        return 1

    logger.info("=== Part 3 pipeline finished successfully. Log: %s ===", log_file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
