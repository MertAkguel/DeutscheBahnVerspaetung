"""Why does training take ~55 minutes instead of ~6? Measure before fixing anything.

Trains a fixed number of trees (no early stopping, so every run does the same work) with the
same data loading and pipeline as models/train.py, and records per run:
- seconds per tree (the number we want to explain),
- memory: size of the training table, peak memory of this process, and the lowest free
  memory of the whole machine (WSL) during the fit, plus swap in use,
then repeats the biggest window with a few changed settings to see which one matters.

Run it with the Docker stack running (that is the real situation of the monthly DAG), and
once with "make down" before (only this process): the difference shows how much the other
containers cost. Takes about 30-40 minutes.

Usage:
    uv run python -m db_delay_mlops.models.benchmark
    uv run python -m db_delay_mlops.models.benchmark --months 1 3 --trees 10   # quick check
"""

import argparse
import gc
import logging
import resource
import threading
import time
from datetime import datetime

import lightgbm as lgb
import polars as pl

from db_delay_mlops.features.build import OUT_DIR
from db_delay_mlops.features.columns import TEXT_FEATURES
from db_delay_mlops.models.preprocessing import CategoryCaster
from db_delay_mlops.models.train import (
    EARLY_STOPPING_ROUNDS,
    LGBM_PARAMS,
    load_months,
    make_pipeline,
    previous_months,
)
from db_delay_mlops.paths import DATA_DIR

logger = logging.getLogger(__name__)

RESULTS_DIR = DATA_DIR / "benchmarks"

# Settings to compare on the biggest window: each changes one suspect, the rest stays as in training
VARIANTS = {
    "as_trained": {},
    "not_deterministic": {"deterministic": False, "force_row_wise": False},  # suspect 2a: reproducibility costs
    "num_leaves_63": {"num_leaves": 63},  # suspect 2b: very big trees (238 leaves)
    "max_bin_63": {"max_bin": 63},  # suspect 3: fewer bins per feature -> cheaper split search
}


def meminfo_gb() -> dict[str, float]:
    """Free memory and swap of the machine (WSL), from /proc/meminfo (Linux only)."""
    values = {}
    with open("/proc/meminfo") as file:
        for line in file:
            key, value = line.split(":")
            values[key] = int(value.split()[0]) / 1024**2  # kB -> GB
    return {"available_gb": values["MemAvailable"], "swap_used_gb": values["SwapTotal"] - values["SwapFree"]}


class MemoryWatcher:
    """Looks at the machine's memory every second while a fit runs (in a background thread)."""

    def __init__(self) -> None:
        self.lowest_available_gb = float("inf")
        self.highest_swap_gb = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def _watch(self) -> None:
        while not self._stop.is_set():
            now = meminfo_gb()
            self.lowest_available_gb = min(self.lowest_available_gb, now["available_gb"])
            self.highest_swap_gb = max(self.highest_swap_gb, now["swap_used_gb"])
            self._stop.wait(1.0)

    def __enter__(self) -> "MemoryWatcher":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()


def peak_process_gb() -> float:
    """Highest memory this Python process has used so far (Linux reports kB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


def fit_once(X, y, trees: int, changes: dict, eval_data: tuple | None = None) -> dict:
    """Fit `trees` trees. With eval_data (X_stop, y_stop) like models/train.py: after every tree the
    model is scored on the stop month for early stopping, and the progress is logged."""
    pipeline = make_pipeline().set_params(model__n_estimators=trees, **{f"model__{k}": v for k, v in changes.items()})
    fit_args = {}
    if eval_data is not None:
        X_stop, y_stop = eval_data
        fit_args = {
            "model__eval_X": CategoryCaster(columns=TEXT_FEATURES).fit(X).transform(X_stop),
            "model__eval_y": y_stop,
            "model__callbacks": [lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False), lgb.log_evaluation(10)],
        }
    with MemoryWatcher() as watcher:
        start = time.perf_counter()
        pipeline.fit(X, y, **fit_args)
        seconds = time.perf_counter() - start
    return {
        "seconds_per_tree": round(seconds / trees, 3),
        "fit_seconds": round(seconds, 1),
        "lowest_available_gb": round(watcher.lowest_available_gb, 2),
        "highest_swap_gb": round(watcher.highest_swap_gb, 2),
        "peak_process_gb": round(peak_process_gb(), 2),
    }


def run(valid_month: str, month_counts: list[int], trees: int) -> pl.DataFrame:
    stop_month = previous_months(valid_month, 1)[0]
    rows = []
    for n in sorted(month_counts):
        months = previous_months(stop_month, n)
        start = time.perf_counter()
        X, y = load_months(months, OUT_DIR)
        load_seconds = time.perf_counter() - start
        table_gb = X.memory_usage(deep=True).sum() / 1024**3
        logger.info("%d month(s): %d rows, table %.2f GB, loaded in %.0f s", n, len(X), table_gb, load_seconds)

        # The biggest window gets all variants, the smaller ones only the training settings
        variants = VARIANTS if n == max(month_counts) else {"as_trained": {}}
        for name, changes in variants.items():
            result = fit_once(X, y, trees, changes)
            logger.info("  %-18s %s", name, result)
            rows.append({"months": n, "rows": len(X), "table_gb": round(table_gb, 2), "variant": name, **result})

        if n == max(month_counts):
            # Like the real training: stop month loaded and scored after every tree (early stopping)
            stop = load_months([stop_month], OUT_DIR)
            result = fit_once(X, y, trees, {}, eval_data=stop)
            logger.info("  %-18s %s", "like_training", result)
            row = {"months": n, "rows": len(X), "table_gb": round(table_gb, 2), "variant": "like_training"}
            rows.append(row | result)
            del stop

        del X, y  # free the table before loading the next, bigger one
        gc.collect()
    return pl.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--valid-month", default="2026-10")
    parser.add_argument("--months", type=int, nargs="+", default=[1, 3, 6, 11], help="training window sizes")
    parser.add_argument("--trees", type=int, default=30, help="trees per fit")
    parser.add_argument("--only-biggest", action="store_true", help="skip the smaller windows (quicker)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    logger.info("machine before start: %s | training settings: %s", meminfo_gb(), LGBM_PARAMS)
    months = [max(args.months)] if args.only_biggest else args.months
    results = run(args.valid_month, months, args.trees)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"benchmark-{datetime.now():%Y%m%d-%H%M}.csv"
    results.write_csv(path)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200):
        print(results)
    logger.info("saved to %s", path)


if __name__ == "__main__":
    main()
