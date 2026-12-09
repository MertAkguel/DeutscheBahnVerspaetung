"""Download monthly processed Deutsche Bahn data from Hugging Face.

Usage:
    uv run python -m db_delay_mlops.data.download --start 2026-09
    uv run python -m db_delay_mlops.data.download --start 2024-07 --end 2026-09
"""

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError

from db_delay_mlops.paths import DATA_DIR

logger = logging.getLogger(__name__)

REPO_ID = "piebro/deutsche-bahn-data"
REPO_TYPE = "dataset"
REMOTE_DIR = "monthly_processed_data"
# Absolute, not Path("data/raw/hf"): Airflow starts bash tasks in a temporary folder,
# a relative path would put the file there and build_features would not find it.
DEFAULT_DATA_DIR = DATA_DIR / "raw" / "hf"
# The dataset is public. token=False sends no token at all: a stale token on the machine
# (HF_TOKEN or a saved `hf auth login`) would otherwise make Hugging Face answer 401.
TOKEN = False


class MonthNotPublishedError(Exception):
    """The month is not on Hugging Face yet (it appears in the first days of the next month)."""


def parse_month(value: str) -> date:
    """Parse 'YYYY-MM' into the first day of that month."""
    year, month = value.split("-")
    return date(int(year), int(month), 1)


def month_range(start: date, end: date) -> list[date]:
    """All months from start to end, both inclusive."""
    months = []
    current = start
    while current <= end:
        months.append(current)
        current = date(current.year + current.month // 12, current.month % 12 + 1, 1)
    return months


def resolve_revision(revision: str) -> str:
    """Turn a branch name like 'main' into a fixed commit hash.

    Pinning the commit makes a download reproducible: 'main' can change at any
    time, a commit hash never does.
    """
    info = HfApi(token=TOKEN).dataset_info(REPO_ID, revision=revision)
    return info.sha


def download_month(month: date, data_dir: Path, revision: str) -> Path:
    """Download one monthly file. Skips the download if the file is already there."""
    filename = f"{REMOTE_DIR}/data-{month:%Y-%m}.parquet"
    try:
        path = hf_hub_download(
            repo_id=REPO_ID,
            repo_type=REPO_TYPE,
            filename=filename,
            revision=revision,
            local_dir=data_dir,
            token=TOKEN,
        )
    except EntryNotFoundError:  # the library only says "404 Client Error"
        raise MonthNotPublishedError(
            f"{month:%Y-%m} is not on Hugging Face yet (dataset commit {revision[:8]}). "
            "New months appear in the first days of the following month; try again later."
        ) from None
    logger.info("Ready: %s", path)
    return Path(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", required=True, type=parse_month, help="First month, YYYY-MM")
    parser.add_argument("--end", type=parse_month, help="Last month, YYYY-MM (default: same as --start)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--revision", default="main", help="Branch, tag or commit of the dataset")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one log line per HTTP request is noise

    revision = resolve_revision(args.revision)
    logger.info("Dataset %s at commit %s", REPO_ID, revision)

    try:
        for month in month_range(args.start, args.end or args.start):
            download_month(month, args.data_dir, revision)
    except MonthNotPublishedError as error:
        logger.error("%s", error)  # one clear line instead of a long traceback
        sys.exit(1)  # still a failure: Airflow marks the task red and retries it


if __name__ == "__main__":
    main()
