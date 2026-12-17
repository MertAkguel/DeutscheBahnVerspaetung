# Model

How the model type was chosen, how it is trained every month, tuned and checked. Back to the [README](../README.md).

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

## Monthly training

`models/train.py` trains one model for a month M (`make train MONTH=YYYY-MM`):

| Part | Months | Used for |
| --- | --- | --- |
| Training | the 11 months before M−1 (about 17 million arrivals) | learning the trees |
| Stop month | M−1 | early stopping: when to stop adding trees |
| Valid month | M | never seen during training; the new model and the current champion are both scored on it |

- **Settings** come from `config/training.toml`, not from the code, so a change is one reviewed line and is logged with every run.
- **Deterministic:** `deterministic = true` and `force_row_wise = true` make LightGBM give the same model for the same data. A retrained model with the same data gets exactly the same PR-AUC, so the quality gate compares models, not random noise.
- **Quality gate** (`models/register.py`): the new model becomes `@champion` only if its PR-AUC on M is higher than the champion's on the same month. If both are equal (within 1e-6), the lower Brier score wins. The old champion becomes `@previous` for a one-command rollback. A model for an older month never replaces a newer champion, so a backfill cannot change production.

## Tuning

`models/tune.py` searches better LightGBM settings with Optuna. It does not run every month; its result is copied into `config/training.toml` by hand after a review.

- **Data:** a 15 % sample of every training month (fixed seed), so the search sees all seasons instead of a few weeks, and each trial takes minutes instead of an hour.
- **Score:** PR-AUC on the stop month. The valid month stays untouched, so it can still judge the tuned model fairly.
- **Search space:** `num_leaves` 31–511, `min_child_samples` 20–2,000, `colsample_bytree` and `subsample` 0.4–1.0, `reg_lambda` 0.001–30 (sizes and penalties on a log scale). `learning_rate` stays at 0.1.
- **Trial 0 is the current setting**, so the study can only report an improvement over what is already in production.
- Every trial is a nested run in the MLflow experiment `db-delay-tuning`; the best settings are saved as `best_lightgbm.toml`.

| Valid month | Old settings | Tuned settings |
| --- | --- | --- |
| October 2026 | 0.5373 | **0.5452** |
| November 2026 (unseen by the tuning) | 0.5252 | **0.5345** |

The tuned settings win on November too, a month that did not exist when they were chosen, so the gain is not luck on one month.

## Calibration

The probabilities of the tuned model are slightly too high on average: it predicted 3.1 percentage points more late trains than there were in October 2026. A sigmoid (Platt) calibration (`models/calibration.py`) fitted on the stop month reduces this gap to 0.7 percentage points.

It is **switched off** (`calibrate = false`). The calibration only changes the probabilities, not their order, so PR-AUC and ROC-AUC, on which the gate and the monitoring decide, stay the same. The monitoring reports the calibration gap every month, and one line in the config switches the calibration on.

## Training time

A full training run takes about 3–5 minutes (the November 2026 champion: 94 trees, 198 s). `models/benchmark.py` measures time and memory of several LightGBM variants on the real data; it showed that earlier runs of almost an hour came from the machine (memory pressure), not from the settings. Every run logs `fit_seconds` in MLflow.
