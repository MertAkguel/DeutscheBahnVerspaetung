"""Monthly pipeline: new month of data -> features -> checks -> monitoring -> (retrain) -> quality gate.

Runs on the 3rd of each month for the month before (the run on 2026-12-03 handles 2026-11),
because a month is only complete once it is over.

    pick_month -> wait_for_data -> download -> build_features -> validate -> monitor -> retrain_needed?
        "retrain": train -> register -> export_champion -> reload_api
        "skip":    keep_champion

Every task only calls one of our modules as a command, in the pipeline venv ($PIPELINE_PYTHON).
Airflow decides when and in which order; what happens is in src/db_delay_mlops/.
"""

from datetime import datetime, timedelta

from airflow.providers.standard.operators.empty import EmptyOperator
from airflow.sdk import dag, task

PY = "$PIPELINE_PYTHON -m db_delay_mlops"


@dag(
    schedule="0 6 3 * *",  # cron: minute 0, hour 6 (UTC), day 3, every month, every weekday
    # First run date whose 12 months of data exist: the run on 2026-10-03 handles 2026-09
    start_date=datetime(2026, 10, 1),
    catchup=False,  # do not run all past months automatically when the DAG is switched on
    max_active_runs=1,  # one training at a time: two would not fit into memory
    default_args={"retries": 1, "retry_delay": timedelta(minutes=5)},
    tags=["training"],
)
def monthly_training():
    @task
    def pick_month(logical_date=None) -> str:
        """The month this run is for: the month before the logical date (2026-12-03 -> "2026-11")."""
        last_day_of_previous_month = logical_date.replace(day=1) - timedelta(days=1)
        return last_day_of_previous_month.strftime("%Y-%m")

    # A sensor: asks every hour "is the month on Hugging Face yet?" and waits up to 3 days.
    # mode="reschedule": between the checks the task gives its slot back instead of sleeping in it.
    @task.sensor(poke_interval=60 * 60, timeout=3 * 24 * 60 * 60, mode="reschedule")
    def wait_for_data(month: str) -> bool:
        import httpx  # imported here: the DAG file is parsed often, the import is only needed when it runs

        url = (
            "https://huggingface.co/datasets/piebro/deutsche-bahn-data/resolve/main/"
            f"monthly_processed_data/data-{month}.parquet"
        )
        # 302 = the file exists (redirect to the download server), 404 = not published yet
        return httpx.head(url, timeout=30).status_code in (200, 302)

    @task.bash(retries=3)  # downloads fail now and then (network), so try more often
    def download(month: str) -> str:
        return f"{PY}.data.download --start {month}"

    @task.bash
    def build_features(month: str) -> str:
        return f"{PY}.features.build --month {month}"

    @task.bash
    def validate(month: str) -> str:
        return f"{PY}.data.validate --month {month}"

    @task.bash
    def monitor(month: str) -> str:
        # Drift + champion on the new month, logged to MLflow; prints "retrain" or "skip" as its last line
        return f"{PY}.monitoring.monitor --month {month}"

    @task.branch
    def retrain_needed(decision: str) -> str:
        """Branching: return the task_id that runs next. The other path is marked "skipped"."""
        return "train" if decision == "retrain" else "keep_champion"

    # Expensive and deterministic: a retry would only repeat the same hour
    @task.bash(retries=0, execution_timeout=timedelta(hours=3))
    def train(month: str) -> str:
        return f"{PY}.models.train --valid-month {month}"  # prints the run id as its last line

    # Not "run_id": Airflow already uses that name for its own run (scheduled__2026-11-03...)
    @task.bash
    def register(mlflow_run_id: str, month: str) -> str:
        return f"{PY}.models.register --run-id {mlflow_run_id} --valid-month {month}"

    @task.bash
    def export_champion() -> str:
        # Copy @champion out of MLflow into data/models/champion (the API's source in the cloud)
        return f"{PY}.models.export"

    @task.bash(retries=3, retry_delay=timedelta(minutes=1))
    def reload_api() -> str:
        # The API loads @champion only at start-up: tell it to load again (harmless if nothing changed).
        # The token header is ignored by an API without RELOAD_TOKEN (local), and required by one with it (cloud).
        return 'curl --fail --silent --show-error -X POST -H "Authorization: Bearer ${RELOAD_TOKEN:-}" $API_URL/reload'

    keep_champion = EmptyOperator(task_id="keep_champion")  # does nothing: makes the "skip" path visible

    month = pick_month()
    checked = wait_for_data(month) >> download(month) >> build_features(month) >> validate(month)
    decision = monitor(month)
    checked >> decision
    mlflow_run_id = train(month)
    retrain_needed(decision) >> [mlflow_run_id, keep_champion]
    register(mlflow_run_id, month) >> export_champion() >> reload_api()


monthly_training()
