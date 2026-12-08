"""Export the current @champion as a plain folder, so the API can run without an MLflow server.

In the cloud there is no MLflow server for the API to ask. So after every new champion the
model is copied out of MLflow into a folder (and later into an S3 bucket):

    data/models/champion/
        model/              the MLflow model files (MLmodel, model.skops, requirements ...)
        model_info.json     name, version, validation month and PR-AUC (what GET /model shows)

The API reads it when MODEL_SOURCE points to the folder (or to s3://<bucket>/champion).
mlflow.sklearn.load_model() reads a folder and an s3:// address the same way.

Written atomically: first into a temporary folder next to it, then swapped in. A reader sees
the old export or the new one, never half of it.

Usage:
    uv run python -m db_delay_mlops.models.export                # into MODEL_EXPORT_DIR
    uv run python -m db_delay_mlops.models.export --out /tmp/x   # somewhere else
"""

import argparse
import logging
import shutil
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from db_delay_mlops.api.schemas import ModelInfo
from db_delay_mlops.models.register import MODEL_NAME
from db_delay_mlops.settings import configure_mlflow, get_settings

logger = logging.getLogger(__name__)

INFO_FILE = "model_info.json"


def champion_info(client: MlflowClient) -> ModelInfo:
    version = client.get_model_version_by_alias(MODEL_NAME, "champion")
    pr_auc = version.tags.get("valid_pr_auc")
    return ModelInfo(
        model_name=MODEL_NAME,
        model_version=str(version.version),
        valid_month=version.tags.get("valid_month"),
        valid_pr_auc=float(pr_auc) if pr_auc else None,
    )


def export_champion(out_dir: Path) -> ModelInfo:
    """Copy the champion's model files and its info into out_dir (replacing an older export)."""
    configure_mlflow()
    info = champion_info(MlflowClient())

    tmp = out_dir.with_name(out_dir.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)  # leftovers of an interrupted export
    tmp.mkdir(parents=True)
    # By version number, like the API: the files belong to exactly the version in model_info.json
    mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{MODEL_NAME}/{info.model_version}", dst_path=str(tmp / "model")
    )
    (tmp / INFO_FILE).write_text(info.model_dump_json(indent=2), encoding="utf-8")

    old = out_dir.with_name(out_dir.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if out_dir.exists():
        out_dir.rename(old)  # keep the previous export until the new one is in place
    tmp.rename(out_dir)
    shutil.rmtree(old, ignore_errors=True)

    logger.info("exported %s v%s (%s) to %s", info.model_name, info.model_version, info.valid_month, out_dir)
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=None, help="target folder (default: MODEL_EXPORT_DIR)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    export_champion(args.out or get_settings().model_export_dir)


if __name__ == "__main__":
    main()
