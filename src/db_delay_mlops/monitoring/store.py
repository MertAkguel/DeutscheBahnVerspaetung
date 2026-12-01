"""Monitoring numbers in Postgres, so Grafana can draw them over the months.

MLflow keeps one run per month with all details (report.md, drift.csv). Grafana cannot
read MLflow, but it reads SQL databases. So every monthly check also writes its numbers
into one table of the database "monitoring" (in the Postgres container of the stack):

    monitoring_metrics
    month       metric            value    champion_version  decision  logged_at
    2026-10-01  roc_auc           0.7976   2                 skip      2026-12-01 14:03
    2026-10-01  late_share        0.2236   2                 skip      2026-12-01 14:03
    2026-10-01  psi_temperature   1.6460   2                 skip      2026-12-01 14:03
    ...

"Long" format: one row per (month, metric) instead of one column per metric. A new metric
needs no new column, and Grafana can pick metrics with WHERE metric IN (...).
The primary key (month, metric) makes the write idempotent: checking a month again
replaces its numbers instead of adding them twice.
"""

import logging
from datetime import date

import polars as pl
import psycopg

from db_delay_mlops.monitoring.decide import Decision
from db_delay_mlops.settings import get_settings

logger = logging.getLogger(__name__)

DATABASE = "monitoring"

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS monitoring_metrics (
    month            date             NOT NULL,
    metric           text             NOT NULL,
    value            double precision NOT NULL,
    champion_version text,
    decision         text,
    logged_at        timestamptz      NOT NULL DEFAULT now(),
    PRIMARY KEY (month, metric)
)
"""

UPSERT = """
INSERT INTO monitoring_metrics (month, metric, value, champion_version, decision)
VALUES (%s, %s, %s, %s, %s)
ON CONFLICT (month, metric) DO UPDATE
SET value = EXCLUDED.value, champion_version = EXCLUDED.champion_version,
    decision = EXCLUDED.decision, logged_at = now()
"""


def metric_rows(performance: dict, drift: pl.DataFrame, decision: Decision, served: dict | None) -> dict[str, float]:
    """All numbers of one monthly check, by metric name (no database needed: easy to test)."""
    numbers = {k: float(v) for k, v in performance.items() if isinstance(v, float)}
    numbers |= {f"psi_{r['feature']}": r["psi"] for r in drift.iter_rows(named=True)}
    numbers["n_strong_drift"] = float((drift["level"] == "strong").sum())
    numbers["retrain"] = 1.0 if decision.retrain else 0.0
    numbers |= served or {}
    return numbers


def ensure_database(url: str) -> None:
    """Create the database "monitoring" if it does not exist yet (only the first time)."""
    admin_url = url.rsplit("/", 1)[0] + "/postgres"  # same server, the always existing maintenance database
    # CREATE DATABASE cannot run inside a transaction, hence autocommit
    with psycopg.connect(admin_url, autocommit=True) as conn:
        exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (DATABASE,)).fetchone()
        if not exists:
            conn.execute(f"CREATE DATABASE {DATABASE}")
            logger.info("created database %s", DATABASE)


def save(month: str, numbers: dict[str, float], champion_version: str, decision: str, url: str) -> None:
    """Write (or replace) all numbers of one month."""
    ensure_database(url)
    first_day = date.fromisoformat(f"{month}-01")  # a real date: Grafana needs a time axis
    with psycopg.connect(url) as conn:  # "with": commit at the end, rollback if anything fails
        conn.execute(CREATE_TABLE)
        with conn.cursor() as cursor:
            cursor.executemany(
                UPSERT, [(first_day, metric, value, champion_version, decision) for metric, value in numbers.items()]
            )
    logger.info("saved %d monitoring numbers for %s to Postgres", len(numbers), month)


def save_if_configured(month: str, numbers: dict[str, float], champion_version: str, decision: str) -> None:
    """Write to Postgres when MONITORING_DB_URL is set (in the Docker stack). Never fails the check:
    MLflow has all numbers anyway, the dashboard is a view on them."""
    url = get_settings().monitoring_db_url
    if not url:
        logger.info("MONITORING_DB_URL not set: numbers only in MLflow, not in the dashboard")
        return
    try:
        save(month, numbers, champion_version, decision, url)
    except psycopg.Error as error:
        logger.warning("could not write monitoring numbers to Postgres: %s", error)
