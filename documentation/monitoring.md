# Monitoring

How the monthly pipeline decides between retraining and keeping the champion. Back to the [README](../README.md).

Once a month is over, its true delays are known. The task `monitor` in the monthly DAG uses this before any training happens (`src/db_delay_mlops/monitoring/`):

| Check | How | Effect |
| --- | --- | --- |
| **Model quality** | the current `@champion` predicts the new month; its ROC-AUC is compared with its value at registration | drop > 0.02 → **retrain** |
| **Model age** | months since the champion's validation month | ≥ 3 months → **retrain** (safety net) |
| **Data drift** | PSI per feature, new month vs. a sample of the 12 months before (< 0.1 stable, > 0.25 strong) | strong drift → warning |
| **Target drift** | late share of the new month vs. at registration | change > 5 percentage points → warning |
| **Calibration** | mean prediction vs. real late share | gap > 3 percentage points → warning |

- **Conditional workflow:** `monitor` prints `retrain` or `skip`, and the branch task `retrain_needed` runs either `train → register → export_champion → reload_api` or `keep_champion`. The training only runs when it is needed; the other path shows as *skipped* in Airflow.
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

## Dashboard

Model quality of the champion on each month (solid: ROC-AUC, dashed: PR-AUC on the right axis):

![Grafana: model quality per month](images/grafana_model_quality.png)

The decision of each monthly run:

![Grafana: decision per month](images/grafana_decision_per_month.png)
