"""Tests for weather.get_json: retry short disturbances, give up on real errors, never call the internet."""

import httpx
import pytest

from db_delay_mlops.features import weather

URL = "https://example.org/forecast"


@pytest.fixture
def server(monkeypatch):
    """A fake Open-Meteo: answers in the order given; records how long get_json would have slept."""
    answers, waits = [], []

    def fake_get(url, params, timeout):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(answer, json={"ok": True}, request=httpx.Request("GET", url))

    monkeypatch.setattr(weather.httpx, "get", fake_get)
    monkeypatch.setattr(weather.time, "sleep", waits.append)  # no real waiting in tests
    return answers, waits


def test_success_needs_no_retry(server):
    answers, waits = server
    answers += [200]
    assert weather.get_json(URL, {}, attempts=3, backoff=1) == {"ok": True}
    assert waits == []


def test_server_hiccup_is_retried_with_growing_waits(server):
    answers, waits = server
    answers += [503, 429, 200]
    assert weather.get_json(URL, {}, attempts=5, backoff=2) == {"ok": True}
    assert waits == [2, 4]  # exponential backoff: 2 s, then 4 s


def test_no_connection_is_retried(server):
    answers, waits = server
    answers += [httpx.ConnectTimeout("too slow"), 200]
    assert weather.get_json(URL, {}, attempts=3, backoff=0.5) == {"ok": True}
    assert waits == [0.5]


def test_wrong_request_is_not_retried(server):
    # 400 = our request is wrong: it would fail the same way every time
    answers, waits = server
    answers += [400]
    with pytest.raises(httpx.HTTPStatusError):
        weather.get_json(URL, {}, attempts=5, backoff=1)
    assert waits == []


def test_gives_up_after_the_last_attempt(server):
    answers, waits = server
    answers += [503, 503, 503]
    with pytest.raises(httpx.HTTPStatusError):  # the API turns this into 503 for the user
        weather.get_json(URL, {}, attempts=3, backoff=1)
    assert waits == [1, 2]  # waited between the attempts, not after the last one
