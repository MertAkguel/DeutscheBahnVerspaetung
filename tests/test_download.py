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
