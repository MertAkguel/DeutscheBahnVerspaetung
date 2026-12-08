# Deutsche Bahn Delay Prediction (db-delay-mlops)

[![CI](https://github.com/MertAkguel/DeutscheBahnVerspaetung/actions/workflows/ci.yml/badge.svg)](https://github.com/MertAkguel/DeutscheBahnVerspaetung/actions/workflows/ci.yml)

An end-to-end MLOps project that predicts whether a Deutsche Bahn train will arrive at a station **at least 6 minutes late**. It is built as the capstone project of the [MLOps Zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp) by DataTalks.Club.

## Project idea

- **Question:** Will ICE 123 arrive on time at Köln Hbf today at 17:42?
- **ML task:** Binary classification with a probability. One row is one stop of one train at one station.
- **Target:** Arrival delay ≥ 6 minutes. The threshold follows the official DB punctuality definition: a stop counts as on time if it is less than 6 minutes late. The delay is computed from the arrival columns (`arrival_change_time − arrival_planned_time`), not from `delay_in_min`, which mostly describes the departure. Cancelled arrivals and the first stop of a ride (no arrival) are excluded. Details in [Target and features](#target-and-features).
- **Prediction time:** the day before. The model only uses information that is already known at that point, for example the weather forecast instead of the observed weather.
- **Why this fits MLOps:** New data arrives every month, and the true delay becomes known afterwards. Strikes, winter and construction work cause real drift. Deployment, monitoring and retraining follow naturally from that.

## Current status

As of 2026-11-24: a monthly Airflow pipeline downloads, builds and validates new data, checks drift and how the current champion does on the new month, retrains LightGBM on a rolling 12-month window only when needed, and promotes the new model only if it beats the champion. A FastAPI service serves the champion in its own container.

| Component | Tool | Status |
| --- | --- | --- |
| Problem description | this README | ✅ |
| Data download and own collector | huggingface_hub, httpx, Polars | ✅ |
| Data analysis and baselines | Jupyter, Polars, Plotly, scikit-learn | ✅ |
| Target and feature definition | this README, `src/db_delay_mlops/features/` | ✅ |
| Experiment tracking and model registry | MLflow 3, LightGBM, quality gate with `@champion` / `@previous` | ✅ |
| Workflow orchestration | Apache Airflow 3 (LocalExecutor), Docker Compose | ✅ |
| Model deployment | FastAPI, Docker | ✅ local container |
| Monitoring with conditional retraining | own PSI drift, champion scored on each new month, Airflow branching, Grafana dashboard | ✅ |
| Best practices | pytest (unit + integration), ruff, pre-commit, Makefile, GitHub Actions | ✅ |
| Demo app | Streamlit: a station's planned arrivals with their delay risk | ✅ |
| Cloud and infrastructure as code | AWS, Terraform | ⬜ planned |

## Architecture

```
                  every month (Airflow DAG monthly_training, 3rd of the month, 06:00 UTC)
 Hugging Face ──► download ──► build_features ──► validate ──► monitor ──┬─ retrain ──► train ──► register
 Open-Meteo        (raw)        (row rules,        (pandera     (drift,   │             (LightGBM,  (quality gate:
 holidays                        features)          schema)      champion │              12 months)  better than
                                                                 on new   └─ skip ────► keep_champion  @champion?)
                                                                 month)
                                                                    │                        │           │
                                                                    ▼                        ▼           ▼
                                                              ┌──────────────────────────────────────────────┐
                                                              │ MLflow: monitoring reports, runs, registry   │
                                                              │ @champion  @previous                         │
                                                              └───────────────────────┬──────────────────────┘
                                                                                      │ loaded at start-up
 client (curl, Streamlit, LLM) ──► POST /predict ──► FastAPI ─────────────────────────┘
                                                     same feature code as training
                                                     + current weather forecast
```

- **Training window:** for a month M, the trees learn on the 11 months before M−1, early stopping uses M−1, and M itself stays unseen. The new model and the champion are both scored on M, so the comparison is fair.
- **Quality gate** (`models/register.py`): the new model replaces `@champion` only if its PR-AUC on M is higher; the old one becomes `@previous` for a one-command rollback. A model for an older month never replaces a newer champion, so a backfill cannot change production.
- **No train-serve skew:** the API builds the 13 features with the same functions as the training pipeline (`features/serving.py`). A test checks on 2,000 real trains that both paths give identical features.
- **Calibration** of the probabilities (`models/calibration.py`) exists but is switched off in `config/training.toml`.

## Quickstart

All commands run in the repository root. `make help` lists every shortcut. For running it (a red task, a rollback, an empty dashboard), see the runbook [OPERATIONS.md](OPERATIONS.md).

**1. Install** (Python packages and git hooks):

```bash
make install
```

**2. Everything else in one command** (needs Docker running; about 30 minutes and 1 GB the first time, most of it building the images):

```bash
make quickstart
```

It downloads and builds three months (August to October 2026), starts the whole stack, trains a small model (learns on August, stops early on September, is compared on October), exports it for the API and runs the monitoring for October, so every UI below already shows something. Check with `docker compose ps`: all services "Up", `airflow-init` "Exited (0)".

The quickstart model learns from one month only, so it is a little weaker than the real one (PR-AUC about 0.52 instead of 0.54 on October 2026), and the drift check warns that it has only 2 of 12 reference months.

**3. The real model (optional):** 12 months of data (about 5 GB) and the full training (about 5 minutes):

```bash
uv run python -m db_delay_mlops.data.download --start 2025-10 --end 2026-11
for m in 2025-10 2025-11 2025-12 2026-01 2026-02 2026-03 2026-04 2026-05 2026-06 2026-07; do make data MONTH=$m; done
make train MONTH=2026-11 && make export && make restart-api
```

| Service | URL | What you can do |
| --- | --- | --- |
| Airflow | http://localhost:8080 | switch on and trigger the DAG `monthly_training`, read task logs |
| MLflow | http://localhost:5000 | runs, metrics, models with the aliases `@champion` and `@previous` |
| API | http://localhost:8000/docs | try every endpoint in the browser |
| Demo | http://localhost:8501 | pick a station and hours: the planned arrivals with their delay risk and the reasons |
| Grafana | http://localhost:3000 | monitoring dashboard: model quality, calibration, drift and decisions per month |

The demo reads the timetable from the DB Timetables API and needs `DB_CLIENT_ID` and `DB_API_KEY` in `.env` (free key, see [Prerequisites](#prerequisites)). Without a key it still offers a form for a single train. The DB publishes the timetable only about 18 hours ahead (measured, not documented), so the timetable tab works for today and tomorrow morning; the single-train form works for the next 7 days.

When the monthly DAG registers a new champion, it exports it and calls `POST /reload`, so the API serves the new model without a restart. After a manual `make train`, run `make export && make restart-api` yourself.

**4. Ask for a prediction:**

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

`planned_arrival` must lie within the next 7 days (the weather forecast is used). `GET /stations` lists the valid station names, `GET /model` the model that answers.

**5. Stop everything** (data, runs and models stay):

```bash
make down
```

## Testing

| Command | What runs | Needs |
| --- | --- | --- |
| `make test` | 80+ unit tests in a few seconds: month windows, row rules, target threshold, data validation, quality gate, feature building for the API, request checks, API endpoints with a tiny real model | nothing (no Docker, no internet) |
| `make integration` | end-to-end tests against the running containers: API ↔ MLflow, the served version equals `@champion`, a prediction with the real weather forecast | `make up` and a champion |
| `make lint` | ruff: style, imports, likely bugs, formatting | nothing |
| `make check` | lint + unit tests, exactly what GitHub Actions runs on every push | nothing |

- **pre-commit** runs ruff and a few file checks (large files, private keys, YAML/TOML syntax) before every `git commit`. Installed by `make install`.
- **The train-serve skew test** (`tests/test_serving.py`) compares API features with the training table for 2,000 real trains of October 2026. It needs the local data and is skipped on GitHub Actions.
- Tests never call external services: weather requests are replaced by fakes, files are written to temporary folders.

## Monitoring

Once a month is over, its true delays are known. The task `monitor` in the monthly DAG uses this before any training happens (`src/db_delay_mlops/monitoring/`):

| Check | How | Effect |
| --- | --- | --- |
| **Model quality** | the current `@champion` predicts the new month; its ROC-AUC is compared with its value at registration | drop > 0.02 → **retrain** |
| **Model age** | months since the champion's validation month | ≥ 3 months → **retrain** (safety net) |
| **Data drift** | PSI per feature, new month vs. a sample of the 12 months before (< 0.1 stable, > 0.25 strong) | strong drift → warning |
| **Target drift** | late share of the new month vs. at registration | change > 5 percentage points → warning |
| **Calibration** | mean prediction vs. real late share | gap > 3 percentage points → warning |

- **Conditional workflow:** `monitor` prints `retrain` or `skip`, and the branch task `retrain_needed` runs either `train → register` or `keep_champion`. The training (about an hour) only runs when it is needed; the other path shows as *skipped* in Airflow.
- **Why drift alone does not retrain:** a single month always differs from a whole year, e.g. the temperature in winter. The model has learned from the past 12 months, including the last winter, so drift is a hint for a human, not proof that the model got worse. The decision rests on the model's measured quality.
- **Why ROC-AUC and not PR-AUC across months:** PR-AUC depends on the share of late trains, which differs from month to month; ROC-AUC does not.
- **Results:** every check is a run `monitor-YYYY-MM` in the MLflow experiment `db-delay-monitoring`, with all metrics (one `psi_<feature>` per feature), the decision as a tag, and `report.md` and `drift.csv` as artifacts.
- **Dashboard:** the same numbers also go into the Postgres database `monitoring`, table `monitoring_metrics` (one row per month and metric; checking a month again replaces its rows). Grafana (http://localhost:3000) reads that table. Data source and dashboard are provisioned from `grafana/`, so they are ready after `make up`. To fill it for past months: `make monitor MONTH=2026-09`.
- **Answers the API really gave:** the API appends every prediction to `data/predictions/predictions-YYYY-MM-DD.jsonl` (one JSON line each). Once the month is over, `monitoring/served.py` matches them with the real arrivals (same station, planned time and destination) and reports `served_roc_auc`, `served_brier` and the mean prediction against the real late share. These numbers are reported but do not trigger retraining, because they rest on few requests.

October 2026, champion v2: ROC-AUC unchanged (0.798), strong drift only in `temperature_2m` (PSI 1.65, an autumn month against the whole year), so the decision was **keep the champion**.

Run it by hand for one month:

```bash
uv run python -m db_delay_mlops.monitoring.monitor --month 2026-10
```

## Prerequisites

**Software**

| Tool | Version | Purpose |
| --- | --- | --- |
| Linux, macOS or Windows 11 with WSL2 (Ubuntu 24.04) | – | Development environment |
| Python | 3.12 | Project language |
| [uv](https://docs.astral.sh/uv/) | ≥ 0.12 | Packages and virtual environment |
| Git | – | Version control |
| Docker with Docker Compose | – | Containers for the API, MLflow, Airflow and monitoring |

**Accounts and access**

- The main data needs **no account**. The dataset, weather and holidays are freely available.
- Optional: a free API key from the [DB API Marketplace](https://developers.deutschebahn.com/) for the Timetables and StaDa APIs. It is only needed to collect data yourself (Plan B, see below) or to rebuild `config/stations.csv`, which is already in the repository.
- A cloud account is only needed in the cloud phase.

**Disk space:** One monthly file is about 60 MB up to October 2025 and about 340 MB from November 2025 on. Plan for a few GB of free space for several months.

## Data

| Source | Content | Access | License |
| --- | --- | --- | --- |
| [piebro/deutsche-bahn-data](https://huggingface.co/datasets/piebro/deutsche-bahn-data) (Hugging Face) | Planned and actual times of all stops, one Parquet file per month (`monthly_processed_data/data-YYYY-MM.parquet`), from July 2024 | free, no sign-up | Data CC BY 4.0 (source: Deutsche Bahn), code MIT |
| [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api) | Weather forecasts made the day before, per station and hour, from January 2024. Cached per month in `data/raw/weather/`. | free, no API key, non-commercial | CC BY 4.0 |
| [`holidays`](https://pypi.org/project/holidays/) (Python package) | Public holidays per federal state | offline | MIT |
| [DB StaDa API](https://developers.deutschebahn.com/) | Station name, category, federal state and coordinates per EVA number, stored in `config/stations.csv` | free API key | see DB API Marketplace |
| [OpenHolidays API](https://www.openholidaysapi.org/en/) | School holidays per federal state (planned, not used yet) | free | see website |

**How the rail dataset is built:** According to its [GitHub README](https://github.com/piebro/deutsche-bahn-data), a GitHub Actions job queries the DB Timetables API four times a day (endpoints `plan` and `fchg`) and turns the raw responses into tables once a month.

**Coverage:** Until 2025-11-02 only the largest stations were collected, after that all of them. This project is limited to those 110 large stations (134 EVA numbers), so the history from July 2024 on is consistent.

**Weather without leakage:** For training we use the forecast that was made the day before (Open-Meteo `_previous_day1`), not the observed weather. This way the model sees the same information in training as it will in production.

**Plan B:** If the dataset is discontinued, the project collects the data itself through the [DB Timetables API](https://developers.deutschebahn.com/) with a free key. Scraping bahn.de is not an option.

## Stations

`config/stations.csv` lists every EVA number that appears in the dataset before the coverage change (146 in total). Each one was looked up in the DB StaDa API for name, category, federal state and coordinates.

- **134 EVA numbers** are rail stations known to StaDa (`collect = true`). They belong to **110 stations**: many large stations have a separate EVA number for their S-Bahn level, Berlin Hbf even has three.
- **12 EVA numbers** are bus stations or tram stops without a StaDa entry (`collect = false`).

| Column | Source | Meaning | Example |
| --- | --- | --- | --- |
| `eva` | dataset | EVA number: DB's ID of a stopping point, with a leading `0` as in the dataset. One station can have several. | `08000207` |
| `xml_station_name` | dataset | Most common name the Timetables API uses for this EVA number. Differs per level of a station. | `Berlin Hbf (S-Bahn)` |
| `n_stops` | dataset | Number of stop records (rows) for this EVA number in the 16 months before 2025-11 | `583068` |
| `n_months` | dataset | In how many of these 16 months the EVA number appears | `16` |
| `stada_name` | StaDa | Official station name, the same for all EVA numbers of one station | `Berlin Hauptbahnhof` |
| `category` | StaDa | DB station category from 1 (largest stations) to 7 (smallest) | `1` |
| `federal_state` | StaDa | Federal state, used for public holidays | `Nordrhein-Westfalen` |
| `lat`, `lon` | StaDa | Coordinates of this EVA number, used for weather and the map | `50.94303`, `6.958729` |
| `is_main_eva` | StaDa | Whether this is the main EVA number of the station | `true` |
| `collect` | derived | `true` if StaDa knows the EVA number: it is a rail station that we collect and model | `true` |

`notebooks/02_station_map.ipynb` draws the stations on an interactive map, coloured by their share of late arrivals. You can filter by train type group and by single train types.

## Train type groups

`train_type` in the data is often an operator brand (`NX` = National Express, `VIA`, `HLB` = Hessische Landesbahn), not a product. Brands also change over time: from 2025-11 on, some lines that were `RE` before appear as `NX`. The data contains 209 different values at our stations, most of them typos and replacement buses with only a few stops.

`config/train_type_groups.csv` maps each train type to one group:

| Group | Train types | Share of arrivals (2024-07 to 2026-09) |
| --- | --- | --- |
| `s_bahn` | 9, e.g. S, SBH (S-Bahn Hannover), AVG (Karlsruhe) | 46.3 % |
| `regional` | 43, e.g. RE, RB, IRE, NX, VIA, HLB, MEX | 39.6 % |
| `long_distance` | 18, e.g. ICE, IC, EC, NJ, FLX, TGV | 12.3 % |
| `exclude` | Bus (no real-time data: 86 % of arrivals exactly on time), CBG | 1.8 % |

- Only train types with at least 1,000 arrivals are mapped. They cover 99.987 % of all arrivals. The remaining 137 types (0.013 %) are treated as unmapped and left out.
- Operators were assigned by their most common line (`line_number`), e.g. `SWE` → `s_bahn` because its most common line is S2. Operators that run both S-Bahn and regional lines are therefore simplified. The `note` column explains every non-obvious choice.
- **Why groups instead of raw train types:** the group stays stable when an operator changes its brand, and it allows evaluating the model per group. The S-Bahn makes up almost half of all arrivals, so an overall metric alone would mostly describe the S-Bahn.
- **Check:** `data/validate.py` warns when more than 0.5 % of a new month's arrivals have a train type that is not in the file, so brand changes are noticed instead of silently dropping trains.

## Target and features

### Prediction setting

The prediction is made **the day before**, e.g. at 18:00 for all stops of the next day. **Leakage rule:** a feature is only allowed if it is already known at that moment. Every feature below was checked against this rule.

### Rows: which stops are used

A row is one arrival of one train at one station. A row is kept if all of the following hold:

| Rule | Why |
| --- | --- |
| The EVA number is one of our 134 rail EVA numbers (`collect = true`, 110 stations) | Consistent history from 2024-07 on |
| `train_group` is `long_distance`, `regional` or `s_bahn` | Buses have no real-time data and would look punctual |
| The stop has a planned arrival (`arrival_planned_time` is set) | The first stop of a ride has no arrival |
| The arrival is not cancelled (`arrival_is_canceled = false`) | Follows the DB definition, see limitations |
| The stop is in the timetable (`has_plan_record = true`) | The day before, only planned stops are known. Unplanned extra stops and short-notice replacement trains do not exist yet at prediction time, so the model should not learn from them. |

Effect of the rules in July 2024 (`notebooks/03_column_selection.ipynb`):

| Step | Rows left |
| --- | --- |
| All rows at the 146 EVA numbers | 2,029,509 |
| + rail EVA number | 1,981,930 |
| + rail train group | 1,908,261 |
| + planned arrival (not the first stop) | 1,489,182 |
| + not cancelled | 1,418,566 |
| + in the timetable | **1,405,544** (20.7 % late) |

The first stop of a ride removes the most rows: many trains start at the large stations we cover.

### Target y

```
arrival_delay_min = arrival_change_time − arrival_planned_time
y = 1 if arrival_delay_min ≥ 6 else 0
```

- Binary classification; the model outputs the probability that y = 1.
- The **arrival** is used, because the question is whether the train *arrives* on time. `delay_in_min` from the dataset mostly describes the departure and is not used.
- Early arrivals (negative delay) count as on time.

### Features X

| Feature | Source | How it is computed | Why it may matter |
| --- | --- | --- | --- |
| `stada_name` | `config/stations.csv` | Official name of the station where this arrival happens, joined via `eva`. All EVA numbers of a station (e.g. its S-Bahn level) share it. | Some stations are bottlenecks (e.g. Hamm, Bielefeld) |
| `line_number` | dataset | Line of the train, e.g. `RE6`, `S1` | Lines share routes and their problems; more stable than the train number |
| `final_destination_station` | dataset | Last station of the ride | Direction and length of the route |
| `train_group` | `config/train_type_groups.csv` | `long_distance`, `regional` or `s_bahn`, mapped from `train_type` | Groups behave very differently (S-Bahn ~11 % late, ICE ~50 %). The group stays stable when an operator changes its brand (e.g. `RE` → `NX`), the raw train type does not. |
| `train_line_station_num` | dataset | Position of this stop within the ride (1 = first stop) | Delays build up along the ride |
| `minutes_since_departure` | dataset | `arrival_planned_time` minus the planned start time of the ride, which is part of the stop `id` (`YYMMDDHHmm`) | How long the train has been on its way |
| `hour` | `arrival_planned_time` | Hour of the planned arrival, 0–23, local German time | Rush hours: the late share rises from 9 % at 4:00 to 28 % at 17:00 (July 2024) |
| `weekday` | `arrival_planned_time` | Day of the week of the planned arrival, ISO numbering: **1 = Monday … 7 = Sunday** (Polars `.dt.weekday()`; Python's `datetime.weekday()` would give 0 = Monday) | Commuter days vs. weekend |
| `month` | `arrival_planned_time` | Month of the planned arrival, 1–12 | Seasons: winter, autumn leaves, summer heat |
| `is_holiday` | [`holidays`](https://pypi.org/project/holidays/) | Whether the date of the planned arrival is a public holiday in the federal state of the station | Different traffic on holidays |
| `temperature_2m` | Open-Meteo Previous Runs API | Temperature 2 m above ground, **forecast made the day before** (`_previous_day1`) for the station's coordinates and the hour of the planned arrival | Heat and frost cause failures of switches and air conditioning |
| `precipitation` | Open-Meteo Previous Runs API | Precipitation in mm, forecast made the day before, same station and hour | Heavy rain |
| `weather_code` | Open-Meteo Previous Runs API | WMO weather code, forecast made the day before, same station and hour. Covers e.g. thunderstorms, snowfall and heavy rain. Heat has no code; it is covered by `temperature_2m`. | Storms and snow disrupt traffic |

**Why the forecast and not the measured weather:** the measured weather of the travel day is not known the day before. A model trained on it would look good in tests and fail in production, because that value does not exist yet when the prediction is made.

**Why the planned and not the actual time:** all time-based features (`hour`, `weekday`, `month`, `is_holiday`, weather) are computed from `arrival_planned_time`. The dataset column `time` and `arrival_change_time` hold the actual time, which already contains the delay.

### How the features are computed

Holidays and weather only need **a time column and a station column**. Federal state and coordinates are looked up in `config/stations.csv` in the background, so the same functions work for training, the API and the demo app.

```python
from db_delay_mlops.features.holidays import add_is_holiday, is_holiday
from db_delay_mlops.features.weather import add_weather, weather_at

# whole DataFrame
arrivals = add_is_holiday(arrivals, time_col="arrival_planned_time", station_col="stada_name")
arrivals = add_weather(arrivals, time_col="arrival_planned_time", station_col="stada_name")

# single stop
is_holiday(datetime(2024, 10, 31, 8, 0), "Hamburg Hbf")  # True: Reformationstag
weather_at(datetime(2024, 7, 15, 17, 42), "Köln Hbf")   # {'temperature_2m': 27.9, 'precipitation': 0.1, 'weather_code': 3}
```

| Module | What it does |
| --- | --- |
| `features/station_info.py` | Reads `config/stations.csv` once (cached) and maps a station name or EVA number to federal state and coordinates. All EVA numbers of a station use the coordinates of its main EVA number. Unknown stations raise an error instead of silently returning empty features. |
| `features/holidays.py` | Builds a table of all public holidays per federal state with the `holidays` package and joins it on (federal state, date of the planned arrival). Duplicates are removed, so two holidays on one day cannot duplicate rows. |
| `features/weather.py` | Finds every month that occurs in the time column, loads it from `data/raw/weather/weather-YYYY-MM.parquet` or fetches it from Open-Meteo first (25 stations per request, 1 s pause), and joins on (station, hour of the planned arrival). `weather_category()` turns WMO codes into readable categories (clear, cloudy, fog, drizzle, rain, heavy rain, snow, thunderstorm). |
| `paths.py` | Absolute project paths, so the code works from the repository root, from `notebooks/` and later from Airflow |

Technical details that matter for correctness:

- **Time zone:** the timetable data and the weather are both in local German time (`Europe/Berlin`). On the night of the autumn clock change, 02:00 exists twice; the weather keeps the first value.
- **Time precision:** the timetable uses nanoseconds, the weather microseconds. Join keys must have the same type, so both are cast to microseconds before the join.
- **Month boundaries:** a monthly file also contains arrivals planned just before midnight of the previous month. `add_weather` loads every month that occurs, so these rows get their weather too.

### Columns that are not used

| Column | Reason |
| --- | --- |
| `delay_in_min`, `arrival_change_time`, `departure_change_time`, `time` | The outcome itself, only known after the ride |
| `arrival_is_canceled`, `departure_is_canceled` | Only known on the travel day; cancelled arrivals are removed |
| `is_replacement_train`, `is_additional_stop`, `replaced_train_type`, `replaced_train_number` | Mostly decided at short notice, not known the day before |
| `train_type` | Replaced by `train_group`, because brands change over time |
| `train_number` | About 15,000 different values that are partly reassigned at the December timetable change; `line_number` carries most of the information |
| `xml_station_name` | Replaced by `stada_name`, which is the same for all levels of a station |
| `eva`, `id`, `train_line_ride_id` | IDs, used for joins and grouping, not as features |

**Considered for later:** school holidays and bridge days, wind speed and gusts, station size (`category`), delay rate of a line in the past 30 days (only computed from data up to the end of the previous month, so training and production see the same information).

## First findings from the data analysis

All numbers refer to arrivals that pass the row rules above.

**Late share by weather forecast, July 2024** (1,405,544 arrivals, 20.7 % late):

| Forecast | Arrivals | Late share |
| --- | --- | --- |
| heavy rain | 55 | 25.5 % |
| rain | 179,637 | 23.0 % |
| thunderstorm | 15,775 | 22.9 % |
| cloudy | 1,057,607 | 20.5 % |
| clear | 147,193 | 19.1 % |
| drizzle | 628 | 14.5 % |
| fog | 4,649 | 13.7 % |

| Forecast temperature | Arrivals | Late share |
| --- | --- | --- |
| 10–20 °C | 644,619 | 18.1 % |
| 20–25 °C | 491,485 | 21.4 % |
| 25–30 °C | 222,428 | 24.4 % |
| ≥ 30 °C | 46,794 | 30.2 % |

**The time of day is a confounder.** It drives both the weather and the delays: fog is almost only forecast between 4:00 and 7:00, when only about 10 % of arrivals are late; heat above 30 °C only between 11:00 and 19:00, when up to 28 % are late. Comparing within the same hours gives a fairer picture:

| Comparison | Without | With | Effect |
| --- | --- | --- | --- |
| Fog, only 4:00–8:59 | 13.0 % | 12.7 % | about 0 |
| Heat ≥ 30 °C, only 15:00–18:59 | 25.6 % | 31.8 % | +6 percentage points |
| Heat ≥ 30 °C, all hours | 18.1 % | 30.2 % | +12 percentage points |

So the "fog makes trains punctual" effect disappears completely, and about half of the heat effect is due to the time of day. A model that gets `hour` and the weather at the same time can separate these effects. Feature importances and SHAP values still only show what **helps the prediction**, not what **causes** delays. Public holidays have a similar confounder: on holidays a Sunday timetable with fewer trains and fewer commuters runs, so `is_holiday` must be read together with `weekday`.

**Other findings:**

- **Train groups differ strongly:** in September 2026 about 12 % of S-Bahn arrivals but 55 % of ICE arrivals were late.
- **Local hot spots:** in September 2026, 76 % of ICE arrivals in Hamm and 83 % in Bielefeld were late, compared with 36 % in Hamm across all trains in July 2024. This is the kind of real drift the monitoring has to detect.
- **Small samples mislead:** a station with a single diverted ICE that was late shows "100 % late". The station map therefore hides stations with fewer than 30 arrivals of the selected train types.
- **Buses have no real-time data:** 86 % of bus arrivals are exactly on time, so buses are excluded.
- **The format of `line_number` changed:** in July 2024 DB trains only had digits (S-Bahn `"1"`), in July 2026 always a prefix (`"S1"`). Without cleaning, the same line would get two different values and the model would see unknown lines in the test data. The feature `line` therefore puts the train type in front of digit-only values.

## Model selection

### First experiment

A small, fast setup to choose the model type (`notebooks/04_build_dataset.ipynb`, `notebooks/05_mlflow_first_run.ipynb`):

| Split | Data | Rows | Late |
| --- | --- | --- | --- |
| `train` | rides starting 2024-07-01 to 2024-07-24 | 1,120,128 | 20.9 % |
| `valid` | rides starting 2024-07-25 to 2024-07-31 | 285,416 | 19.7 % |
| `test` | July 2026, used once at the very end | 1,326,948 | 23.4 % |

- The split is made **first**, by **ride start**: all stops of a ride stay in the same split, and everything learned from data (e.g. categories, lookup tables) only sees `train`.
- `valid` is used to compare models and for early stopping, `test` only for the final model.
- Metrics: **PR-AUC** (main metric, because only about 20 % of arrivals are late), ROC-AUC, **Brier score** and log loss (both check whether the probabilities are right).
- Every run is logged in MLflow with the tag `stage` (`baseline`, `candidate`, `tuning`).

### Results on `valid`

| Model | Stage | PR-AUC ↑ | ROC-AUC ↑ | Brier ↓ | Log loss ↓ | Training time |
| --- | --- | --- | --- | --- | --- | --- |
| Constant: training late share for every stop | baseline | 0.197 | 0.500 | 0.159 | 0.497 | – |
| Late share per train group × hour (72-row table) | baseline | 0.356 | 0.693 | 0.145 | 0.458 | – |
| Logistic regression, all 13 features (one-hot, scaled) | baseline | 0.452 | 0.773 | 0.133 | 0.418 | ~30 s |
| **LightGBM**, 100 trees | candidate | **0.494** | **0.792** | **0.128** | **0.404** | **~7 s** |
| XGBoost, 100 trees | candidate | 0.492 | 0.790 | 0.129 | 0.408 | ~13 s |
| CatBoost, 100 trees | candidate | 0.470 | 0.777 | 0.132 | 0.414 | ~22 s |

↑ higher is better, ↓ lower is better. All tree models use their default settings except the number of trees.

What the steps show:

- **Constant → train group × hour (+0.16 PR-AUC):** the two most obvious effects, train group and time of day, already explain a lot.
- **→ logistic regression (+0.10):** the other features (station, line, destination, position on the ride, weather, holidays) add real information.
- **→ gradient boosting (+0.04):** trees learn **interactions** that a linear model cannot, e.g. the S1 *in Munich* versus the S1 *in Berlin*, or heat *in the afternoon* versus heat in the morning.

### Why LightGBM

- **Best quality at equal effort:** with 100 trees each, LightGBM has the best PR-AUC, Brier score and log loss. CatBoost reached a slightly higher PR-AUC (0.497) only with its default of 1,000 trees, which took about 10 minutes instead of 7 seconds.
- **Fastest:** about 2× faster than XGBoost and 3× faster than CatBoost at 100 trees. This matters for hyperparameter tuning (dozens of training runs) and for the monthly retraining on all months, which is 10–20× more data than this experiment.
- **Handles our data as it is:** categories such as station and line directly, and missing values (no line for most long-distance trains) without extra steps. The only preparation is `CategoryCaster`, which gives every table the categories of `train`.
- **Explainable:** feature importances and SHAP values work well with tree models.

The differences between the three libraries are small (0.024 PR-AUC). More training months and better features are expected to matter more than the choice of library.

## Project structure

```
config/
  stations.csv              # 146 EVA numbers with StaDa master data
  train_type_groups.csv     # train type -> long_distance / regional / s_bahn / exclude
  training.toml             # training switches, e.g. calibrate = false
dags/
  monthly_training.py       # Airflow: download -> build -> validate -> monitor -> (train -> register)
notebooks/
  01_explore_hf_data.ipynb  # first look at the data
  02_station_map.ipynb      # interactive map, filter by train group and train type
  03_column_selection.ipynb # row rules, target, time, holiday and weather features
  04_build_dataset.ipynb    # train / valid / test files for the first experiment
  05_mlflow_first_run.ipynb # baselines and model comparison in MLflow
  06_tuning_and_champion.ipynb # early stopping, tuning, model registry, test
src/db_delay_mlops/
  paths.py                  # absolute project paths
  data/
    download.py             # monthly files from Hugging Face, pinned to a commit
    validate.py             # pandera schema + plausibility checks of a built month
    timetable.py            # planned arrivals of a station (Timetables API XML) for the demo
    stations.py             # builds config/stations.csv with the StaDa API
    db_api.py               # DB API client: rate limits, retries, raw responses
    collect.py              # own collection of raw plan and fchg responses
  features/
    build.py                # one month: row rules, target, all features -> data/processed/
    serving.py              # the same features for API requests (no train-serve skew)
    station_info.py         # station -> federal state, coordinates
    holidays.py             # is_holiday
    weather.py              # day-ahead forecasts (training) and current forecasts (API)
    columns.py              # feature lists and target, shared by all notebooks and scripts
  models/
    train.py                # monthly training, logged to MLflow
    register.py             # quality gate and aliases @champion / @previous
    calibration.py          # optional probability calibration (off by default)
    preprocessing.py        # CategoryCaster, FillMissingText: saved together with the model
    evaluate.py             # metrics used to compare all models
  monitoring/
    drift.py                # PSI per feature: new month vs. the 12 months before
    performance.py          # the current champion scored on the new month
    decide.py               # rules: retrain or keep the champion, warnings
    served.py               # logged API predictions vs. real arrivals
    store.py                # monthly numbers -> Postgres table monitoring_metrics (for Grafana)
    monitor.py              # runs all checks, logs to MLflow, prints retrain/skip for Airflow
  api/
    schemas.py              # Pydantic: what the API accepts and answers
    predictor.py            # loads @champion, predicts, explains, warns about unknown values
    prediction_log.py       # appends every prediction to data/predictions/
    main.py                 # FastAPI app and endpoints, incl. POST /reload
  demo/
    app.py                  # Streamlit demo: timetable + API
tests/                      # unit tests; tests/integration/ needs the running stack
Dockerfile                  # Airflow image with the pipeline in its own venv
Dockerfile.api              # slim image for the API
docker-compose.yaml         # Postgres, MLflow, Airflow, API, Streamlit demo, Grafana
grafana/                    # Grafana data source and dashboard, loaded at start-up
Makefile                    # shortcuts: make help
OPERATIONS.md               # runbook: what to do when something happens
data/                       # not in git: downloaded and collected data
mlflow_store/               # not in git: MLflow database and model files
```

## Getting the data

All commands run from the repository root. For the usual monthly steps, `make data MONTH=YYYY-MM` is enough (see [Quickstart](#quickstart)).

```bash
# 1. Monthly files from Hugging Face (about 5 GB for 2024-07 to 2026-09)
uv run python -m db_delay_mlops.data.download --start 2024-07 --end 2026-09

# 2. Station list (needs a DB API key in .env and the months before 2025-11 from step 1)
uv run python -m db_delay_mlops.data.stations

# 3. Own collection of raw data: current changes + plan of the next hour (needs a DB API key)
uv run python -m db_delay_mlops.data.collect run
```

The DB API key goes into a `.env` file that is never committed:

```
DB_CLIENT_ID=...
DB_API_KEY=...
```

The download pins the dataset to a fixed Hugging Face commit, so a repeated download returns the same files.

Weather data needs no command: `add_weather` fetches every missing month from Open-Meteo on first use and caches it in `data/raw/weather/`. The free API allows 600 calls per minute, 5,000 per hour and 10,000 per day; one month for all 110 stations costs about 220 calls.

## Coverage and limitations

- **Only 110 large stations.** Predictions only cover arrivals at these stations. Smaller stations have been in the data only since November 2025 and have few stops, which is not enough for a fair test.
- **Not representative of DB as a whole.** Large hubs collect delays from many directions. At our stations 20–24 % of arrivals are at least 6 minutes late (2024-07 to 2026-09), while across all stations in September 2026 it was about 16 %.
- **Cancellations are excluded from the target.** About 4 % of planned arrivals at our stations are cancelled (3.9–4.6 % in 2024-07, 2025-01 and 2026-09). Cancellations cluster on chaotic days (storms, strikes), so the remaining data looks better than reality. The cancellation share is therefore tracked separately in monitoring. A three-class target (on time / late / cancelled) is possible future work.
- **"Actual" times are the last reported times**, not measured arrivals. If a delay was never captured by a snapshot of the `fchg` endpoint, the stop keeps its planned time and looks on time.
- **Minute resolution.** Delays are only known in whole minutes, so stops near the 6-minute threshold are uncertain.
- **Weather only at the station of arrival.** A storm 200 km earlier on the route of an ICE is not seen by the model.
- **Weather is a forecast.** It can be wrong; that is intended, because production has the same uncertainty.
- **Regional holidays below state level are not covered**, e.g. the Augsburger Friedensfest or Assumption Day only in parts of Bavaria.
- **Train type groups are simplified.** Operators that run both S-Bahn and regional lines were assigned by their most common line.
- **Correlation is not causation.** The findings above describe associations in the data; confounders such as the time of day can create or hide effects.

## Attribution

Rail data: Deutsche Bahn, prepared by [piebro/deutsche-bahn-data](https://github.com/piebro/deutsche-bahn-data), CC BY 4.0. Weather data: [Open-Meteo.com](https://open-meteo.com/), CC BY 4.0.

The own collector in `src/db_delay_mlops/data/` (`db_api.py`, `collect.py`) is a rewrite inspired by the collection approach of [piebro/deutsche-bahn-data](https://github.com/piebro/deutsche-bahn-data) (MIT License, © Piet Brömmel & Contributors): store raw API responses unchanged, then parse them in a separate step.
