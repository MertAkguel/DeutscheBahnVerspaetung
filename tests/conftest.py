"""Shared test setup. pytest loads this file automatically before any test.

Safety net: no test may ever use the real DB API key. The key lives in the .env file of the
repository, and since paths.ENV_FILE is absolute, it would be found from any folder.
This fixture runs for EVERY test (autouse) and makes the key invisible:
- the .env file is not read (env_file=None),
- DB_CLIENT_ID and DB_API_KEY are removed from the environment.
Tests that need a key set fake values themselves (see tests/test_demo.py, fixture db_key).
"""

import pytest

from db_delay_mlops.data.db_api import DBApiSettings


@pytest.fixture(autouse=True)
def no_real_db_key(monkeypatch):
    monkeypatch.setitem(DBApiSettings.model_config, "env_file", None)
    monkeypatch.delenv("DB_CLIENT_ID", raising=False)
    monkeypatch.delenv("DB_API_KEY", raising=False)
