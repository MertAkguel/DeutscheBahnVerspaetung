"""Tests for the quality gate rules in models/register.py."""

import pytest

from db_delay_mlops.models.register import beats_champion, is_older_than_champion


@pytest.mark.parametrize(
    ("new", "champion", "promote"),
    [
        (0.50, None, True),  # first model ever: nothing to beat
        (0.54, 0.47, True),  # better
        (0.5373, 0.5373, False),  # exactly as good (our first Airflow run): champion stays
        (0.45, 0.47, False),  # worse
    ],
)
def test_beats_champion(new, champion, promote):
    assert beats_champion(new, champion) is promote


@pytest.mark.parametrize(
    ("new_pr_auc", "new_brier", "promote"),
    [
        (0.5452, 0.1367, True),  # same ranking, more honest probabilities (v3 + calibration): promote
        (0.5452, 0.1385, False),  # same ranking, worse probabilities: champion stays
        (0.5452, 0.1379, False),  # same ranking, same Brier: nothing gained
        (0.5460, 0.1400, True),  # better ranking wins even with a worse Brier: PR-AUC counts first
        (0.5440, 0.1300, False),  # worse ranking is not saved by a better Brier
        (0.5452 + 1e-9, 0.1367, True),  # a tiny float difference is still a tie
    ],
)
def test_brier_breaks_a_tie(new_pr_auc, new_brier, promote):
    champion = {"pr_auc": 0.5452, "brier": 0.1379}  # champion v3 on October 2026
    assert beats_champion(new_pr_auc, champion["pr_auc"], new_brier, champion["brier"]) is promote


@pytest.mark.parametrize(
    ("valid_month", "champion_month", "older"),
    [
        ("2026-09", "2026-10", True),  # backfill: must not replace the champion
        ("2025-12", "2026-01", True),  # across the year
        ("2026-10", "2026-10", False),  # same month: normal comparison
        ("2026-11", "2026-10", False),  # the normal monthly run
        ("2026-09", None, False),  # champion without month tag (v1): no guard
    ],
)
def test_is_older_than_champion(valid_month, champion_month, older):
    assert is_older_than_champion(valid_month, champion_month) is older
