"""Every file path must be absolute: Airflow starts tasks in a temporary folder, not in the repository."""

from db_delay_mlops import paths
from db_delay_mlops.data import collect, db_api, download
from db_delay_mlops.data.db_api import DBApiSettings
from db_delay_mlops.features import build


def test_project_paths_are_absolute():
    for name in ["PROJECT_ROOT", "DATA_DIR", "CONFIG_DIR", "HF_DIR", "DB_API_RAW_DIR", "WEATHER_DIR", "ENV_FILE"]:
        assert getattr(paths, name).is_absolute(), name


def test_modules_use_the_project_paths(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # pretend to be started somewhere else, like an Airflow task
    assert collect.RAW_DIR == paths.DB_API_RAW_DIR
    assert build.HF_DIR == paths.HF_DIR
    assert download.DEFAULT_DATA_DIR.is_absolute()


def test_env_file_is_looked_up_in_the_repository():
    # Only WHERE it would be read; the file itself (with the DB key) is never opened here.
    # (DBApiSettings.model_config["env_file"] is switched off in every test by tests/conftest.py)
    assert db_api.ENV_FILE == paths.PROJECT_ROOT / ".env"


def test_no_test_can_see_the_real_db_key():
    # The safety net of tests/conftest.py is active
    assert DBApiSettings.model_config["env_file"] is None
