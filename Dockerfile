# Airflow image with our pipeline code.
#
# Two separate Python environments in one image:
# - Airflow's own (from the base image): runs scheduler, API server and the DAG files
# - ours in /opt/pipeline/.venv: runs the pipeline steps (polars, lightgbm, mlflow, ...)
# The tasks call our steps as commands (python -m db_delay_mlops...), so the two sets
# of packages never have to agree on versions.

FROM apache/airflow:3.3.2-python3.12

# LightGBM needs the OpenMP library (OSError: libgomp.so.1 without it)
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /opt/pipeline && chown airflow:0 /opt/pipeline

# Same uv version as on the host, copied from its official image
COPY --from=ghcr.io/astral-sh/uv:0.12.21 /uv /usr/local/bin/uv

USER airflow
WORKDIR /opt/pipeline
ENV UV_PROJECT_ENVIRONMENT=/opt/pipeline/.venv \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_CACHE_DIR=/opt/uv-cache

# --mount=type=cache: uv's download cache lives next to the image, only while building
# (uid 50000 = user airflow, so it may write there). Without it, ~1 GB of downloaded
# packages would be frozen into the image for nothing.

# 1) Only the dependencies: this layer is cached as long as pyproject.toml and uv.lock do not change.
#    README.md is NOT copied here: every README edit would otherwise rebuild this ~1 GB layer.
COPY --chown=airflow:0 pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/opt/uv-cache,uid=50000,gid=0 uv sync --frozen --no-dev --no-install-project

# 2) Our code and config: changes often, so it comes last (uv needs README.md to build our package)
COPY --chown=airflow:0 README.md ./
COPY --chown=airflow:0 src ./src
COPY --chown=airflow:0 config ./config
RUN --mount=type=cache,target=/opt/uv-cache,uid=50000,gid=0 uv sync --frozen --no-dev

# data/ is not in the image: it is mounted as a volume (see docker-compose.yaml)
ENV PIPELINE_PYTHON=/opt/pipeline/.venv/bin/python
