# Deutsche Bahn Delay Prediction

[![CI](https://github.com/MertAkguel/DeutscheBahnVerspaetung/actions/workflows/ci.yml/badge.svg)](https://github.com/MertAkguel/DeutscheBahnVerspaetung/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
[![License](https://img.shields.io/github/license/MertAkguel/DeutscheBahnVerspaetung)](LICENSE)

**Predicts the day before whether a Deutsche Bahn train will arrive at least 6 minutes late, checks itself every month on the real delays, retrains only when its quality drops, and explains every prediction.**

An end-to-end MLOps project, built as the capstone of the [MLOps Zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp) by DataTalks.Club.

![Demo: planned arrivals of a station with their delay risk](documentation/images/demo.png)

## At a glance

- **Question:** Will the RE 1 arrive on time at Köln Hbf tomorrow at 17:42? The answer is a probability, the risk level, and the features that pushed it up or down.
- **Data:** all arrivals at 110 large German stations since July 2024 (about 1.4 million per month), plus the weather forecast made the day before and public holidays.
- **Model:** LightGBM, tuned with Optuna, trained every month on the last 11 months. **PR-AUC 0.54** on a month it has never seen, against 0.22 for guessing.
- **Automation:** an Airflow pipeline waits for each new month, validates it, monitors the champion, and only then retrains, gates, exports and hot-reloads the model into the API.
- **Engineering:** Docker Compose stack (Airflow, MLflow, Postgres, FastAPI, Streamlit, Grafana), 155 unit tests plus integration tests, CI on every push, one-command quickstart.

## Results

**Model choice** (first experiment, one month of data, PR-AUC on a held-out week, details in [model.md](documentation/model.md)):

| Model | PR-AUC | What it adds |
| --- | --- | --- |
| Constant: average late share | 0.197 | nothing, the floor |
| Late share per train group × hour | 0.356 | the two obvious effects |
| Logistic regression, 13 features | 0.452 | station, line, route, weather, holidays |
| **LightGBM** | **0.494** | interactions, e.g. heat *in the afternoon* or the S1 *in Munich* |

**The monthly model on unseen months** (trained on 11 months, early stopping on the next, scored on the month after that):

| Model | October 2026 | November 2026 |
| --- | --- | --- |
| v2: first monthly model | 0.5373 | 0.5252 |
| v3: tuned settings ([Optuna](documentation/model.md#tuning)) | **0.5452** | 0.5345 |
| v4: tuned, retrained with October data, **current `@champion`** | – | **0.5399** |

- **Tuning helped on a month it never saw:** +0.008 on October, +0.009 on November, which did not exist when the settings were chosen.
- **Fresh data helped as well:** v4 adds another +0.005 on November (ROC-AUC 0.805, Brier score 0.137).
- **Monitoring, October 2026:** the champion's ROC-AUC was unchanged (0.798), only the temperature drifted (an autumn month against a whole year), so the pipeline **kept the champion** instead of retraining. [How it decides](documentation/monitoring.md).

## Architecture

```mermaid
flowchart LR
    subgraph sources["Data sources"]
        HF["Hugging Face<br/>DB timetable data"]
        OM["Open-Meteo<br/>day-ahead forecast"]
    end

    subgraph dag["Airflow DAG monthly_training (3rd of each month)"]
        direction LR
        W["wait_for_data<br/>(sensor)"] --> D[download] --> B[build_features] --> V[validate] --> M[monitor]
        M -->|retrain| T[train] --> R["register<br/>(quality gate)"] --> E[export_champion] --> RL[reload_api]
        M -->|skip| K[keep_champion]
    end

    HF --> W
    OM --> B
    MLF[("MLflow<br/>runs, registry<br/>@champion @previous")]
    PG[("Postgres<br/>monitoring_metrics")]
    GF[Grafana]
    API["FastAPI<br/>/predict"]
    DEMO["Streamlit demo"]

    M --> MLF
    M --> PG --> GF
    T --> MLF
    R --> MLF
    E -->|"model folder or S3"| API
    RL -.->|"POST /reload"| API
    OM -->|"current forecast"| API
    DEMO --> API
```

## How it works

**Data and features.** One row is one arrival of one train at one station; the target is an arrival delay of at least 6 minutes, the official DB definition. The 13 features only use what is known the day before: planned time, station, line, destination, position on the ride, public holidays, and the weather *forecast* instead of the measured weather. → [data.md](documentation/data.md), [features.md](documentation/features.md)

**Training and quality gate.** For a month M, LightGBM learns on the 11 months before M−1, stops early on M−1, and is scored on M together with the current champion. It becomes `@champion` only if its PR-AUC on M is higher; the old one stays as `@previous` for a rollback. Settings live in `config/training.toml`, training is deterministic. → [model.md](documentation/model.md)

**Orchestration.** Airflow runs the pipeline on the 3rd of each month. A sensor waits up to three days for the new month to be published, so a late upload is not an error. Each step is idempotent and can be rerun on its own. → [OPERATIONS.md](OPERATIONS.md)

**Serving.** FastAPI loads the champion from an exported folder (or S3) and builds the features with the same code as training, verified by a test on 2,000 real trains. It fetches the current weather forecast, explains each prediction, logs it, and reloads a new champion without a restart.

**Monitoring.** Once a month is over, the champion predicts it: if its ROC-AUC drops by more than 0.02, or it is three months old, the pipeline retrains. Data drift (PSI per feature), target drift and calibration only raise warnings. All numbers go to MLflow and to Postgres for the Grafana dashboard. → [monitoring.md](documentation/monitoring.md)

**Engineering.** Configuration through environment variables, health checks so services start in the right order, retries with backoff for external APIs, unit and integration tests, ruff and pre-commit, a Makefile, and GitHub Actions that lint, test and build both images.

## Quickstart

Needs Docker, [uv](https://docs.astral.sh/uv/), `make` and about 1 GB of disk. On Windows, run it inside WSL2. All commands run in the repository root; `make help` lists every shortcut.

```bash
make install       # Python packages and git hooks
make quickstart    # downloads the data and the ready-made images (built by CI), then trains and starts
```

The images come from the GitHub Container Registry, so nothing is built on your machine. After changing the code, `make build` builds them locally instead.

`make quickstart` downloads three months (August to October 2026), starts the stack, trains a small model, exports it for the API and runs the monitoring for October, so every UI already shows something:

| Service | URL | What you can do |
| --- | --- | --- |
| Demo | http://localhost:8501 | pick a station: the planned arrivals with their delay risk and the reasons |
| API | http://localhost:8000/docs | try every endpoint in the browser |
| Airflow | http://localhost:8080 (no login locally) | switch on and trigger the DAG `monthly_training`, read task logs |
| MLflow | http://localhost:5000 | runs, metrics, models with `@champion` and `@previous` |
| Grafana | http://localhost:3000 | model quality, calibration, drift and decisions per month |

The quickstart model learns from one month only, so it is a little weaker than the real one (PR-AUC about 0.52 instead of 0.54), and the drift check warns that it has only 2 of 12 reference months. The real model needs 12 months of data (about 5 GB) and about 5 minutes of training:

```bash
uv run python -m db_delay_mlops.data.download --start 2025-10 --end 2026-11
for m in 2025-10 2025-11 2025-12 2026-01 2026-02 2026-03 2026-04 2026-05 2026-06 2026-07; do make data MONTH=$m; done
make train MONTH=2026-11 && make export && make restart-api
```

Ask for a prediction (`planned_arrival` must lie within the next 7 days, because the weather forecast is used):

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"station": "Köln Hbf", "train_type": "RE", "line_number": "1",
       "final_destination": "Aachen Hbf", "stop_number": 5,
       "planned_arrival": "2026-11-25T17:42:00", "ride_start": "2026-11-25T17:11:00"}'
```

```json
{"probability_late": 0.69, "risk": "high", "model_version": "2", "warnings": [],
 "top_reasons": [{"feature": "final_destination_station", "contribution": 0.6}, ...]}
```

The demo's timetable tab reads the DB Timetables API and needs a free key from the [DB API Marketplace](https://developers.deutschebahn.com/) as `DB_CLIENT_ID` and `DB_API_KEY` in `.env`. Without a key it offers a form for a single train. `make down` stops everything; data, runs and models stay. When something goes wrong (a red task, a rollback, an empty dashboard), see the runbook [OPERATIONS.md](OPERATIONS.md).

## Screenshots

**Airflow: the monthly DAG.** This run found no reason to retrain, so it took the `keep_champion` branch and skipped `train`, `register` and `reload_api`.

![Airflow DAG](documentation/images/monthly_training-graph.png)

| MLflow: model registry with aliases | FastAPI: interactive docs |
| --- | --- |
| ![MLflow registry](documentation/images/mlflow.png) | ![API docs](documentation/images/api.png) |

**Grafana: quality of the champion on each month**, at registration and on the new month (more in [monitoring](documentation/monitoring.md#dashboard)).

![Grafana: model quality per month](documentation/images/grafana_model_quality.png)

## Design decisions

| Decision | Why | Alternative not taken |
| --- | --- | --- |
| Weather **forecast from the day before**, not the measured weather | Production only has the forecast; training on measured weather would look good in tests and fail live | Observed weather |
| **Train groups** instead of raw train types | Operators rename their trains (`RE` → `NX`); a group stays stable | Raw `train_type` |
| **11 + 1 + 1 months** per training | Early stopping and scoring on different months, so the gate compares new model and champion on data neither has seen | Scoring on the early-stopping month |
| **PR-AUC** for the gate, **ROC-AUC** for monitoring | Only about 22 % are late, so PR-AUC shows the quality on the rare class; across months the late share changes, which moves PR-AUC but not ROC-AUC | One metric for both |
| Retrain on **measured quality**, not on drift alone | A winter month always drifts against a whole year; the model has seen winters before | Retrain on every drift alarm |
| **Own PSI** instead of Evidently | Evidently 0.7 did not work with pandas 3; PSI is a few lines that are fully tested | Evidently |
| **Sensor** for missing data, **retries** for failures | A month that is not published yet is waiting, not failing; a 503 from an API is a short failure | Retrying until the data appears |
| **Same feature code** for training and serving | No train-serve skew, checked by a test on real trains | A separate feature path in the API |
| API loads an **exported champion** (folder or S3) | The API starts without the MLflow server, which is what a cloud deployment needs | Loading from MLflow at every start |
| **Deterministic** LightGBM | The same data gives the same model, so the gate compares models, not noise | Faster, non-deterministic training |
| Calibration **built but off** | It fixes the average probability but not the ranking the gate decides on; one config line switches it on | Always calibrate |

## MLOps Zoomcamp criteria

| Criterion | Where in this project |
| --- | --- |
| Problem description | this README, [features.md](documentation/features.md) |
| Cloud | ⬜ planned: AWS with Terraform (see Roadmap); today the whole stack runs in Docker Compose |
| Experiment tracking and model registry | MLflow: every training, tuning and monitoring run; registry with `@champion` / `@previous` |
| Workflow orchestration | Airflow 3 DAG `monthly_training`: sensor, branching, idempotent tasks |
| Model deployment | FastAPI in its own container, champion export, hot reload with a token |
| Model monitoring | PSI drift, target drift, calibration, champion quality on each month; conditional retraining; Grafana dashboard |
| Reproducibility | `make quickstart`, pinned dataset commit, `uv.lock`, deterministic training |
| Best practices | unit and integration tests, ruff, pre-commit, Makefile, GitHub Actions CI with image builds |

## Testing and CI

| Command | What runs | Needs |
| --- | --- | --- |
| `make test` | 155 unit tests in a few seconds: data rules, features, quality gate, monitoring, API with a tiny real model, demo | nothing (no Docker, no internet) |
| `make integration` | the running stack end to end: API ↔ MLflow, served version equals `@champion`, a prediction with the real weather forecast | `make up` and a champion |
| `make check` | ruff + unit tests, exactly what GitHub Actions runs on every push | nothing |

GitHub Actions also builds both Docker images and starts the API image as a smoke test. Tests never call external services: weather requests are faked, files go to temporary folders, and the DB API key is hidden from every test.

## Project structure

```
config/             stations, train type groups, training.toml (model settings)
dags/               Airflow DAG monthly_training
documentation/      details: data, features, model, monitoring
notebooks/          exploration, station map, first experiments
src/db_delay_mlops/
  data/             download, validation, DB API client and collector, timetable for the demo
  features/         row rules, target, features; serving.py builds the same features for the API
  models/           train, register (quality gate), export, tune, benchmark, calibration
  monitoring/       drift, champion quality, decision, served predictions, Postgres store
  api/              FastAPI app, predictor, prediction log
  demo/             Streamlit demo
  settings.py       all configuration from environment variables
tests/              unit tests; tests/integration/ needs the running stack
grafana/            data source and dashboard, provisioned at start-up
Dockerfile          Airflow image with the pipeline in its own environment
Dockerfile.api      slim API image
docker-compose.yaml Postgres, MLflow, Airflow, API, demo, Grafana
Makefile            shortcuts: make help
OPERATIONS.md       runbook: what to do when something happens
```

## Limitations

- **Only 110 large stations**, where 20–24 % of arrivals are late, more than across all stations (about 16 %).
- **Cancelled arrivals are excluded** from the target, so chaotic days look better than they were.
- **Weather only at the station of arrival**; a storm earlier on the route is not seen.
- **Runs locally** so far; the cloud deployment is the next step.

All limitations: [data.md](documentation/data.md#coverage-and-limitations).

## Roadmap

1. **AWS with Terraform:** the API on a managed container service, the champion export in S3, secrets in a secrets manager.
2. **LLM assistant:** ask in plain language ("Will my train to Aachen tomorrow evening be late?"); the LLM finds the train in the timetable and calls the API.
3. **More features:** school holidays, the recent delay rate of a line.

## Attribution

Rail data: Deutsche Bahn, prepared by [piebro/deutsche-bahn-data](https://github.com/piebro/deutsche-bahn-data), CC BY 4.0. Weather data: [Open-Meteo.com](https://open-meteo.com/), CC BY 4.0.

The own collector in `src/db_delay_mlops/data/` (`db_api.py`, `collect.py`) is a rewrite inspired by the collection approach of [piebro/deutsche-bahn-data](https://github.com/piebro/deutsche-bahn-data) (MIT License, © Piet Brömmel & Contributors): store raw API responses unchanged, then parse them in a separate step.
