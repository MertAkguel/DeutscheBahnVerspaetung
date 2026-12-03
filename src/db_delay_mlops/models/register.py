"""Quality gate: register a newly trained model as @champion only if it beats the current one.

Fair comparison: the new model was evaluated on `valid_month`. The current champion is
evaluated again on the SAME month, so both are judged on the same data. A score from
another month says little, because the late share and the conditions change.

Aliases in the registry:
- @champion: the model the API serves
- @previous: the champion before it, to roll back quickly if something goes wrong

Usage:
    uv run python -m db_delay_mlops.models.register --run-id <run id from train.py> --valid-month 2026-09
"""

import argparse
import logging

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from db_delay_mlops.models.evaluate import evaluate
from db_delay_mlops.models.train import load_months
from db_delay_mlops.settings import configure_mlflow

logger = logging.getLogger(__name__)

MODEL_NAME = "db-delay-lightgbm"
MIN_IMPROVEMENT = 0.0  # PR-AUC points the new model must be better by; 0.0 = any improvement
# Two PR-AUCs this close are "equal": the same trees give the same ranking, but the champion's value
# is recomputed here while the new one comes from the training run (tiny float differences possible).
PR_AUC_TIE = 1e-6


def champion_scores(client: MlflowClient, valid_month: str) -> tuple[dict | None, str | None]:
    """All metrics (pr_auc, brier, ...) of the current champion on valid_month, and its version.
    (None, None) if there is no champion yet."""
    try:
        champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
    except MlflowException:
        return None, None  # first run ever: nothing to compare with

    # By version number: if the alias moved meanwhile, the scores still belong to this version
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{champion.version}")
    X_valid, y_valid = load_months([valid_month])
    p_valid = model.predict_proba(X_valid)[:, 1]
    return evaluate(y_valid, p_valid), str(champion.version)


# The two gate rules as plain functions: no MLflow needed, so they are easy to test.
def is_older_than_champion(valid_month: str, champion_month: str | None) -> bool:
    """Backfill guard: a model for an older month must never replace a newer champion.

    "YYYY-MM" strings sort like dates, so < works. Unknown champion month -> no guard.
    """
    return champion_month is not None and valid_month < champion_month


def beats_champion(
    new_pr_auc: float,
    champion_pr_auc: float | None,
    new_brier: float | None = None,
    champion_brier: float | None = None,
) -> bool:
    """Promote if there is no champion yet, or if the new model ranks the trains better (PR-AUC).

    Tie-break: with EQUAL PR-AUC, the lower Brier score wins. Same ranking, but probabilities
    closer to reality (e.g. the same trees plus calibration). Without Brier values: equal is not enough.
    """
    if champion_pr_auc is None:
        return True
    if new_pr_auc > champion_pr_auc + MIN_IMPROVEMENT + PR_AUC_TIE:
        return True
    is_tie = abs(new_pr_auc - champion_pr_auc) <= PR_AUC_TIE
    has_briers = new_brier is not None and champion_brier is not None
    return is_tie and has_briers and new_brier < champion_brier


def champion_valid_month(client: MlflowClient) -> str | None:
    """valid_month of the current champion (version tag set below), or None if unknown."""
    try:
        champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
    except MlflowException:
        return None
    return champion.tags.get("valid_month")


def model_uri_of(client: MlflowClient, run) -> str:
    """Where the model of this run is stored (models:/m-...).

    Runs from train.py carry it as the tag model_uri. Older runs (logged before the tag
    existed) are looked up: MLflow 3 remembers which run a logged model came from.
    """
    if "model_uri" in run.data.tags:
        return run.data.tags["model_uri"]
    models = client.search_logged_models(
        experiment_ids=[run.info.experiment_id],
        filter_string=f"source_run_id = '{run.info.run_id}'",
    )
    if not models:
        raise ValueError(f"run {run.info.run_id} has no logged model")
    return models[0].model_uri


def register_if_better(run_id: str, valid_month: str) -> dict:
    """Compare the model of run_id with the champion on valid_month; register and move the alias if better."""
    configure_mlflow()
    client = MlflowClient()

    run = client.get_run(run_id)
    new_pr_auc = run.data.metrics["pr_auc"]
    model_uri = model_uri_of(client, run)

    champion_month = champion_valid_month(client)
    if is_older_than_champion(valid_month, champion_month):
        with mlflow.start_run(run_id=run_id):
            mlflow.set_tag("gate_decision", "skipped_older_month")
        logger.info(
            "skipped: %s is older than the champion's month %s, champion stays",
            valid_month,
            champion_month,
        )
        return {
            "valid_month": valid_month,
            "new_pr_auc": new_pr_auc,
            "champion_month": champion_month,
            "promoted": False,
        }

    old_scores, old_version = champion_scores(client, valid_month)
    old_pr_auc = old_scores["pr_auc"] if old_scores else None
    old_brier = old_scores["brier"] if old_scores else None
    new_brier = run.data.metrics.get("brier")
    promoted = beats_champion(new_pr_auc, old_pr_auc, new_brier, old_brier)

    result = {
        "valid_month": valid_month,
        "new_pr_auc": new_pr_auc,
        "champion_pr_auc": old_pr_auc,
        "new_brier": new_brier,
        "champion_brier": old_brier,
        "champion_version": old_version,
        "promoted": promoted,
    }

    # Write the decision into the new run, so it is visible in MLflow next to the metrics
    with mlflow.start_run(run_id=run_id):
        mlflow.set_tag("gate_decision", "promoted" if promoted else "rejected")
        if old_scores is not None:
            mlflow.log_metrics({"champion_pr_auc_same_month": old_pr_auc, "champion_brier_same_month": old_brier})

    if promoted:
        version = mlflow.register_model(model_uri, MODEL_NAME).version
        if old_version is not None:
            client.set_registered_model_alias(MODEL_NAME, "previous", old_version)
        client.set_registered_model_alias(MODEL_NAME, "champion", version)
        client.set_model_version_tag(MODEL_NAME, version, "valid_month", valid_month)
        client.set_model_version_tag(MODEL_NAME, version, "valid_pr_auc", f"{new_pr_auc:.4f}")
        result["new_version"] = version
        logger.info(
            "promoted: version %s is @champion (pr_auc %.4f vs. %s, brier %s vs. %s)",
            version,
            new_pr_auc,
            old_pr_auc,
            new_brier,
            old_brier,
        )
    else:
        logger.info(
            "rejected: pr_auc %.4f vs. champion %.4f, brier %s vs. %s: not better, champion stays",
            new_pr_auc,
            old_pr_auc,
            new_brier,
            old_brier,
        )

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--run-id",
        required=True,
        help="MLflow run of the new model (printed by models/train.py)",
    )
    parser.add_argument(
        "--valid-month",
        required=True,
        help="YYYY-MM, the same month the new model was validated on",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    register_if_better(args.run_id, args.valid_month)


if __name__ == "__main__":
    main()
