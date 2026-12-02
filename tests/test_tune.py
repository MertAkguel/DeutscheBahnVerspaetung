"""Tests for models/tune.py: the result must be valid TOML that config/training.toml can take over."""

import tomllib

from db_delay_mlops.models.tune import toml_block, toml_value


def test_toml_values():
    assert toml_value(True) == "true"  # bool before int: True is an int in Python
    assert toml_value(False) == "false"
    assert toml_value(0.123456) == "0.1235"
    assert toml_value(238) == "238"


def test_block_reads_back_as_the_same_settings():
    params = {"num_leaves": 127, "subsample": 0.75, "deterministic": True}
    assert tomllib.loads(toml_block(params)) == {"lightgbm": params}
