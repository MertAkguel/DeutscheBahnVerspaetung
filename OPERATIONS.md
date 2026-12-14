# Operations runbook

What to do when something happens. The [README](README.md) explains what the project is and how to start it; this page is for running it.

All commands run in the repository root. `make help` lists the shortcuts.

## Where to look first

| Question | Where |
| --- | --- |
| Did this month's run work? | Airflow http://localhost:8080 → `monthly_training` → Grid |
| Why did a task fail? | click the task → **Logs**, or `logs/dag_id=monthly_training/run_id=.../task_id=.../attempt=N.log` |
| Which model answers right now? | `curl localhost:8000/model` |
| Which model is champion, which is previous? | MLflow http://localhost:5000 → Models → `db-delay-lightgbm` |
| How did the model do this month, and why retrain or not? | Grafana http://localhost:3000, or MLflow experiment `db-delay-monitoring` → run `monitor-YYYY-MM` → `report.md` |
| Is every container up? | `docker compose ps` (all `Up`, `airflow-init` `Exited (0)`) |

## The monthly run

The DAG `monthly_training` runs on the 3rd of each month at 06:00 UTC for the month before (the run on 2026-12-03 handles 2026-11).

```
pick_month → wait_for_data → download → build_features → validate → monitor → retrain_needed
    "retrain": train → register → export_champion → reload_api
    "skip":    keep_champion
```

A normal month without retraining takes about 3 minutes; with retraining about 10.

**Grid colours:** green = done, red = failed, yellow = waiting for a retry, turquoise = a sensor waiting for its condition (not an error), pink = skipped (the branch not taken), orange = not run because a task before it failed.

## Situations

### `wait_for_data` is turquoise for hours

**Nothing to do.** The month is not on Hugging Face yet; it usually appears in the first days of the next month. The sensor checks every hour for up to 3 days and continues by itself.

If it turns red after 3 days: check https://huggingface.co/datasets/piebro/deutsche-bahn-data (is the dataset still updated?). Once the file is there, clear `wait_for_data` (↻, without upstream).

### `download` is red

Network or Hugging Face problem (the sensor already confirmed the file exists). Read the log, then clear `download`; the tasks after it run again automatically.

### `validate` is red

The new month looks broken, so the pipeline stopped before training on it. The log names the reason:

| Message | Meaning | What to do |
| --- | --- | --- |
| `only N rows (expected at least 500,000)` | the monthly file is incomplete | wait for a corrected upload, then clear `download` |
| a pandera `SchemaError` (column, check, failing values) | a column has impossible values or a wrong type | look at the values in `data/processed/arrivals/arrivals-YYYY-MM.parquet`; fix `features/build.py` if the source format changed (like the `line_number` format in 2026) |

Warnings in the log (late share outside 5–60 %, unknown train types above 0.5 %) do not stop the run but need a look: new train types belong in `config/train_type_groups.csv`.

### `monitor` decided "retrain", but `train` is red

Read the `train` log. Common causes: a training month is missing in `data/processed/arrivals/` (build it with `make data MONTH=YYYY-MM`), or not enough memory (training needs about 4 GB; `free -h`). `train` has no retries on purpose: it is deterministic, a retry would repeat the same failure. Fix the cause, then clear `train`.

### `register` says "rejected"

**Not an error.** The new model was not better than the champion on the same month (PR-AUC; at equal PR-AUC the lower Brier score wins). The champion stays. The decision is the tag `gate_decision` on the training run in MLflow.

### The API serves a bad model: roll back

The previous champion is still in the registry as `@previous`. No retraining needed:

```bash
uv run python -c "from mlflow import MlflowClient; import mlflow; mlflow.set_tracking_uri('http://localhost:5000'); MlflowClient().set_registered_model_alias('db-delay-lightgbm', 'champion', '<previous version>')"
make export
make restart-api
curl localhost:8000/model   # check the version
```

The same can be done in the MLflow UI: Models → `db-delay-lightgbm` → the previous version → add the alias `champion`.

### A new champion was trained by hand, but the API still shows the old one

`make train` registers, but does not export or reload (the DAG does). Run:

```bash
make export
make restart-api
```

### The API answers 503

A service behind it is down: the weather forecast (Open-Meteo) did not answer after 3 tries. Usually short; check https://open-meteo.com. A 422 means the request is wrong (unknown station, arrival more than 7 days ahead); the message says which field.

### Grafana is empty

The dashboard shows the Postgres table `monitoring_metrics`, which only the monitoring fills. Fill a month with `make monitor MONTH=YYYY-MM`; check the time range (top right, default last year).

### A month must be processed again or caught up

Every task is idempotent: running it again gives the same result.

- **One step again:** clear that task in Airflow.
- **A whole past month:** `make data MONTH=YYYY-MM`, then optionally `make monitor MONTH=YYYY-MM`.
- **Backfill in Airflow** (past run dates): `docker compose exec airflow-scheduler airflow backfill create --dag-id monthly_training --from-date 2026-10-01 --to-date 2026-10-31`. A model for an older month never replaces a newer champion (backfill guard in `models/register.py`), so a backfill cannot change production.

### A container is not up

```bash
docker compose ps
docker compose logs --tail=50 <service>
docker compose up -d <service>
```

All services have `restart: always`. MLflow needs up to 3 minutes on the first start (`make wait-mlflow`).

## Changing things safely

| Change | How | Then |
| --- | --- | --- |
| LightGBM settings | `config/training.toml`, section `[lightgbm]`; new values come from `models/tune.py` | `make build` (the config is inside the Airflow image) |
| Calibration on/off | `config/training.toml`, `calibrate` | `make build` |
| Retrain and warning thresholds | top of `src/db_delay_mlops/monitoring/decide.py` | `make build` |
| Code in `src/` | edit, `make check` | `make build` (the code is inside the images) |
| The DAG | `dags/monthly_training.py` | nothing: the folder is mounted, Airflow reads it within seconds |
| Train type groups | `config/train_type_groups.csv` | `make build` |

## Settings (environment variables)

All in `src/db_delay_mlops/settings.py`, with defaults for running locally:

| Variable | Default | Set in Docker Compose to |
| --- | --- | --- |
| `MLFLOW_TRACKING_URI` | `http://127.0.0.1:5000` | `http://mlflow:5000` |
| `API_URL` | `http://localhost:8000` | `http://api:8000` |
| `MONITORING_DB_URL` | not set (numbers only in MLflow) | `postgresql://airflow:airflow@postgres:5432/monitoring` |
| `PREDICTION_LOG_DIR` | `data/predictions` | `/app/data/predictions` (mounted) |
| `MODEL_SOURCE` | `mlflow` (ask MLflow for `@champion`) | `mlflow`; in the cloud the export, e.g. `s3://<bucket>/champion` |
| `MODEL_EXPORT_DIR` | `data/models/champion` | – |
| `RELOAD_TOKEN` | not set (no check on `POST /reload`) | not set locally; a secret in the cloud |

The DB API key (`DB_CLIENT_ID`, `DB_API_KEY`) lives only in `.env`, which is never committed and never copied into an image.

## Data and backups

| What | Where | Lost by |
| --- | --- | --- |
| raw and built months | `data/` | deleting the folder (can be downloaded and built again) |
| MLflow runs and models | `mlflow_store/` | deleting the folder: **back it up**, it holds every champion |
| Airflow run history, monitoring table | Docker volume `postgres-db` | `docker compose down -v` |
| Grafana settings (the dashboard itself is in git) | Docker volume `grafana-data` | `docker compose down -v` |

`docker compose down` keeps everything; only `down -v` deletes the two Docker volumes.
