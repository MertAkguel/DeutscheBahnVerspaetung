# Short names for the commands used most. "make help" lists them.
# Recipes must be indented with a TAB, not spaces.

# On Windows, make would run recipes in cmd.exe, which has no grep, tail, mkdir -p or $(...).
# Use the sh.exe that ships with Git for Windows instead, so the same recipes work everywhere.
# Elsewhere installed? Override with: make GIT_SH=D:/Tools/Git/bin/sh.exe <target>
ifeq ($(OS),Windows_NT)
GIT_SH ?= C:/PROGRA~1/Git/bin/sh.exe
ifeq ($(wildcard $(GIT_SH)),)
$(error Git Bash not found at $(GIT_SH). Install Git for Windows or pass GIT_SH=<path to sh.exe>)
endif
SHELL := $(GIT_SH)
else
SHELL := /bin/bash  # not /bin/sh: on Ubuntu that is "dash", which knows no pipefail
endif
# pipefail: "a | b" fails when a fails, not only when b fails. Without it, "train | tail -1" in the
# target train would report success even if the training crashed (tail itself never fails).
.SHELLFLAGS := -o pipefail -c

# Python on Windows writes into a pipe ("train | tail -1") with the old code page cp1252, which has
# no emoji. MLflow prints "<runner emoji> View run ..." after each run, so make train crashed there. UTF-8 for every
# Python started by make (on Linux and macOS it already is the default).
export PYTHONUTF8 := 1

# Default month; override with: make data MONTH=2026-11
MONTH ?= 2026-10
# Months the trees learn from; the quickstart uses 1 to be fast
TRAIN_MONTHS ?= 11
# The three months the quickstart downloads: one to train on, one to stop on, one to compare on
QUICK_MONTHS := 2026-08 2026-09 2026-10

.PHONY: help install lint format test integration check data monitor up down restart-api logs train export api demo \
	quickstart wait-mlflow check-docker build

help:  ## Show this list
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  %-12s %s\n", $$1, $$2}'

install:  ## Install all packages and the git hooks
	uv sync
	uv run pre-commit install

lint:  ## Check code style and likely bugs
	uv run ruff check
	uv run ruff format --check

format:  ## Fix style automatically
	uv run ruff check --fix
	uv run ruff format

test:  ## Run the unit tests (seconds, no Docker, no internet)
	uv run pytest -m "not integration"

integration:  ## Test the running stack end to end (needs: make up)
	uv run pytest -m integration -v

check: lint test  ## Everything CI runs

data:  ## Download, build and validate one month, e.g. make data MONTH=2026-11
	uv run python -m db_delay_mlops.data.download --start $(MONTH)
	uv run python -m db_delay_mlops.features.build --month $(MONTH)
	uv run python -m db_delay_mlops.data.validate --month $(MONTH)

monitor:  ## Monitoring for one month inside the stack (MLflow + Grafana), e.g. make monitor MONTH=2026-09
	docker compose exec airflow-scheduler sh -c '$$PIPELINE_PYTHON -m db_delay_mlops.monitoring.monitor --month $(MONTH)'

check-docker:  ## Stop early with a clear message if Docker is not running
	@docker info >/dev/null 2>&1 || { echo "Docker is not running. Start Docker Desktop (or the Docker service), wait until it is ready, then run this again."; exit 1; }

# Downloads the images CI published on ghcr.io. If that fails (offline, fork), "up -d" builds them here instead.
up: check-docker  ## Start everything: Airflow :8080, MLflow :5000, API :8000, demo :8501, Grafana :3000
	mkdir -p data/predictions logs mlflow_store  # created by you, not by Docker (which would make them root's)
	docker compose pull --ignore-pull-failures
	docker compose up -d

build: check-docker  ## After changing src/, config/ or a Dockerfile: build the images here and restart
	mkdir -p data/predictions logs mlflow_store
	docker compose up -d --build

down:  ## Stop the stack (data, runs and models stay)
	docker compose down

restart-api:  ## Reload the API after a new champion
	docker compose restart api

logs:  ## Follow the logs of the scheduler
	docker compose logs -f airflow-scheduler

train:  ## Train and register one month by hand, e.g. make train MONTH=2026-11
	run_id=$$(uv run python -m db_delay_mlops.models.train --valid-month $(MONTH) --n-train-months $(TRAIN_MONTHS) \
		| tail -1) && \
	uv run python -m db_delay_mlops.models.register --run-id $$run_id --valid-month $(MONTH)

# check-docker first: fail in a second, not after downloading 1 GB
quickstart: check-docker  ## From zero to a running stack with a small model: 3 months of data, images from ghcr.io
	@echo "== 1/5 data: $(QUICK_MONTHS)"
	for month in $(QUICK_MONTHS); do $(MAKE) data MONTH=$$month || exit 1; done
	@echo "== 2/5 start Postgres, MLflow, Airflow, API, demo, Grafana"
	$(MAKE) up
	$(MAKE) wait-mlflow
	@echo "== 3/5 small model: learn on 2026-08, stop on 2026-09, compare on 2026-10"
	$(MAKE) train MONTH=2026-10 TRAIN_MONTHS=1
	@echo "== 4/5 export the champion and let the API load it"
	$(MAKE) export
	$(MAKE) restart-api
	@echo "== 5/5 monitoring for 2026-10 (fills Grafana)"
	$(MAKE) monitor MONTH=2026-10
	@echo "Done: Airflow :8080, MLflow :5000, API :8000/docs, demo :8501, Grafana :3000"

wait-mlflow:  ## Wait until MLflow answers (it needs a while on the first start)
	@for i in $$(seq 1 60); do curl -sf http://localhost:5000/health >/dev/null && exit 0; sleep 5; done; \
		echo "MLflow did not start within 5 minutes: docker compose logs mlflow"; exit 1

export:  ## Copy the current @champion out of MLflow into data/models/champion
	uv run python -m db_delay_mlops.models.export

api:  ## Run the API locally with auto-reload, for development (MLflow must run)
	uv run uvicorn db_delay_mlops.api.main:app --reload --port 8000

demo:  ## Run the Streamlit demo locally, for development (the API must run)
	uv run streamlit run src/db_delay_mlops/demo/app.py
