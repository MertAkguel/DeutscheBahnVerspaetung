"""Tune the LightGBM settings with Optuna on a sample of all training months.

Why again: the settings in config/training.toml come from 3 weeks of July 2024 (notebook 06).
The monthly model learns from 11 months of all seasons. A 15 % sample of EACH month keeps
every season in the same proportion and makes one trial take about a minute instead of five.

Fair setup (same months as models/train.py for valid_month):
- learn on a sample of the 11 training months,
- early stopping AND the score on the stop month (the month before valid_month),
- valid_month itself is never touched: the quality gate compares on it later, and tuning on
  it would give the new settings an unfair advantage there.

Trial 0 is always the current config, so the result says directly whether tuning helped.
The learning rate stays fixed (0.1): a small one would again need thousands of trees on all data.

Caveat: settings that are best on 15 % are not always best on 100 % (min_child_samples depends
on the amount of data). So this is step 1; step 2 is a normal training with the new settings
and the quality gate on valid_month.

Usage:
    uv run python -m db_delay_mlops.models.tune --valid-month 2026-10 --trials 40
Result: MLflow experiment "db-delay-tuning" (one run, every trial as a nested run) and a
[lightgbm] block to paste into config/training.toml.
"""

import argparse
import logging
import time

import lightgbm as lgb
import mlflow
import optuna
import polars as pl

from db_delay_mlops.features.build import OUT_DIR
from db_delay_mlops.features.columns import FEATURES, TARGET, TEXT_FEATURES
from db_delay_mlops.models.evaluate import evaluate
from db_delay_mlops.models.preprocessing import CategoryCaster
from db_delay_mlops.models.train import (
    EARLY_STOPPING_ROUNDS,
    LGBM_PARAMS,
    SEED,
    load_months,
    make_pipeline,
    previous_months,
)
from db_delay_mlops.settings import configure_mlflow

logger = logging.getLogger(__name__)

EXPERIMENT = "db-delay-tuning"
TUNED = ["num_leaves", "min_child_samples", "colsample_bytree", "subsample", "reg_lambda"]


def load_sample(months: list[str], fraction: float):
    """The same fraction of every month (fixed seed), as pandas, ready for the pipeline."""
    frames = [
        pl.read_parquet(OUT_DIR / f"arrivals-{m}.parquet", columns=[*FEATURES, TARGET]).sample(
            fraction=fraction, seed=SEED
        )
        for m in months
    ]
    df = pl.concat(frames).with_columns(pl.col(TEXT_FEATURES).cast(pl.Categorical))
    return df.select(FEATURES).to_pandas(), df[TARGET].to_numpy()


def toml_value(value) -> str:
    """Python value -> TOML text: True -> true, 0.123456 -> 0.1235, 238 -> 238."""
    if isinstance(value, bool):  # before int: in Python, True is also an int
        return "true" if value else "false"
    if isinstance(value, float):
        return str(round(value, 4))
    return str(value)


def toml_block(params: dict) -> str:
    """The [lightgbm] section for config/training.toml."""
    return "\n".join(["[lightgbm]"] + [f"{key} = {toml_value(value)}" for key, value in params.items()])


def suggest(trial: optuna.Trial) -> dict:
    """The search space. log=True: try small values as often as large ones (31..63 like 255..511)."""
    return {
        "num_leaves": trial.suggest_int("num_leaves", 31, 511, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 2000, log=True),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "subsample": trial.suggest_float("subsample", 0.4, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
    }


def tune(valid_month: str, fraction: float, n_trials: int) -> dict:
    stop_month = previous_months(valid_month, 1)[0]
    train_months = previous_months(stop_month, 11)
    X, y = load_sample(train_months, fraction)
    X_stop, y_stop = load_months([stop_month])
    X_stop_prepared = CategoryCaster(columns=TEXT_FEATURES).fit(X).transform(X_stop)
    logger.info(
        "tuning on %d rows (%.0f %% of %s..%s), scored on %s",
        len(X),
        100 * fraction,
        train_months[0],
        train_months[-1],
        stop_month,
    )

    def objective(trial: optuna.Trial) -> float:
        params = LGBM_PARAMS | suggest(trial)  # | = take the config, overwrite the tuned keys
        pipeline = make_pipeline().set_params(**{f"model__{k}": v for k, v in params.items()})
        start = time.perf_counter()
        pipeline.fit(
            X,
            y,
            model__eval_X=X_stop_prepared,
            model__eval_y=y_stop,
            model__callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
        )
        metrics = evaluate(y_stop, pipeline.predict_proba(X_stop)[:, 1]) | {
            "best_iteration": pipeline[-1].best_iteration_,
            "fit_seconds": time.perf_counter() - start,
        }
        with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
            mlflow.log_params({k: params[k] for k in TUNED})
            mlflow.log_metrics(metrics)
        logger.info(
            "trial %d: pr_auc %.4f, %d trees | %s",
            trial.number,
            metrics["pr_auc"],
            metrics["best_iteration"],
            {k: params[k] for k in TUNED},
        )
        return metrics["pr_auc"]

    configure_mlflow()
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"tune-{valid_month}"):
        mlflow.log_params(
            {
                "valid_month": valid_month,
                "stop_month": stop_month,
                "fraction": fraction,
                "n_trials": n_trials,
                "n_rows": len(X),
            }
        )
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
        study.enqueue_trial({k: LGBM_PARAMS[k] for k in TUNED})  # trial 0 = today's settings, the baseline
        optuna.logging.set_verbosity(optuna.logging.WARNING)  # our own log line per trial is enough
        study.optimize(objective, n_trials=n_trials)

        baseline = study.trials[0].value
        best = study.best_trial
        block = toml_block(LGBM_PARAMS | best.params)
        mlflow.log_metrics({"baseline_pr_auc": baseline, "best_pr_auc": best.value, "gain": best.value - baseline})
        mlflow.log_text(block + "\n", "best_lightgbm.toml")

    logger.info(
        "baseline (current config): %.4f | best (trial %d): %.4f | gain %+.4f",
        baseline,
        best.number,
        best.value,
        best.value - baseline,
    )
    print(block)  # paste into config/training.toml if the gain is worth it
    return {"baseline": baseline, "best": best.value, "params": best.params}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--valid-month", default="2026-10", help="the gate month; tuning never touches it")
    parser.add_argument("--fraction", type=float, default=0.15, help="share of every training month")
    parser.add_argument("--trials", type=int, default=40)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tune(args.valid_month, args.fraction, args.trials)


if __name__ == "__main__":
    main()
