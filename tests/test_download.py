"""Tests for data/download.py: month ranges, the data folder, and a month that is not published yet."""

from datetime import date

import pytest
from huggingface_hub.errors import EntryNotFoundError

from db_delay_mlops.data import download
from db_delay_mlops.paths import DATA_DIR


def test_month_range_crosses_the_year():
    months = download.month_range(date(2025, 11, 1), date(2026, 2, 1))
    assert months == [date(2025, 11, 1), date(2025, 12, 1), date(2026, 1, 1), date(2026, 2, 1)]


def test_data_folder_is_absolute():
    # Airflow runs bash tasks in a temporary folder: a relative path would download to the wrong place
    assert download.DEFAULT_DATA_DIR.is_absolute()
    assert download.DEFAULT_DATA_DIR == DATA_DIR / "raw" / "hf"


def test_month_not_on_hugging_face_gives_a_clear_error(monkeypatch, tmp_path):
    def not_there(**kwargs):
        raise EntryNotFoundError("404 Client Error")  # what the library raises, with its unhelpful text

    monkeypatch.setattr(download, "hf_hub_download", not_there)
    with pytest.raises(download.MonthNotPublishedError, match="2026-11 is not on Hugging Face yet"):
        download.download_month(date(2026, 11, 1), tmp_path, revision="abcdef1234567890")


def test_never_sends_a_token(monkeypatch, tmp_path):
    # Public dataset: an expired token on the machine must not turn the download into a 401
    seen = {}

    class FakeApi:
        def __init__(self, token=None):
            seen["api_token"] = token

        def dataset_info(self, repo_id, revision):
            return type("Info", (), {"sha": "abc123"})()

    def fake_download(**kwargs):
        seen["download_token"] = kwargs.get("token")
        return str(tmp_path / "data-2026-10.parquet")

    monkeypatch.setattr(download, "HfApi", FakeApi)
    monkeypatch.setattr(download, "hf_hub_download", fake_download)

    assert download.resolve_revision("main") == "abc123"
    download.download_month(date(2026, 10, 1), tmp_path, revision="abc123")
    assert seen == {"api_token": False, "download_token": False}
