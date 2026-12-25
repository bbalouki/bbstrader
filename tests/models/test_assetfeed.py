import io
import json
from datetime import date, timedelta
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import pytest

from bbstrader.models.assetfeed import (
    ALLOWED_DAYS,
    ASSET_CLASSES,
    CACHE_SECONDS,
    AssetFeedData,
    AssetFeedError,
)

KEY = "test-key-123"
URLOPEN = "bbstrader.models.assetfeed.urlopen"


def _payload(kind, points):
    return {
        "success": True,
        "data": {
            "asset": {"class": "stock", "identifier": "AAPL", "name": "Apple"},
            "kind": kind,
            "series": [{"date": d, "value": v} for d, v in points],
        },
        "meta": None,
    }


class _Response:
    def __init__(self, body):
        self._body = body if isinstance(body, bytes) else json.dumps(body).encode()

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _fake_urlopen(by_kind):
    """Return a urlopen replacement that answers per `kind` and records requests."""
    calls = []

    def fake(request, timeout=None):
        calls.append(request)
        kind = parse_qs(urlparse(request.full_url).query)["kind"][0]
        answer = by_kind[kind]
        if isinstance(answer, Exception):
            raise answer
        return _Response(answer)

    fake.calls = calls
    return fake


def _http_error(code, body=None):
    raw = json.dumps(body).encode() if isinstance(body, dict) else (body or b"")
    return HTTPError("https://api.assetfeed.com", code, "err", {}, io.BytesIO(raw))


@pytest.fixture(autouse=True)
def no_env_key(monkeypatch):
    monkeypatch.delenv("ASSETFEED_API_KEY", raising=False)


@pytest.fixture
def client():
    return AssetFeedData(api_key=KEY)


def test_get_daily_success(mocker, client):
    fake = _fake_urlopen(
        {
            "mentions": _payload(
                "mentions",
                [("2026-12-08", 1184), ("2026-12-09", 1240), ("2026-12-10", 990)],
            ),
            "index": _payload(
                "index",
                [("2026-12-08", 61.5), ("2026-12-09", 58.0), ("2026-12-10", 64.25)],
            ),
        }
    )
    mocker.patch(URLOPEN, fake)

    df = client.get_daily("AAPL", asset_class="stock", days=7)

    assert df.columns.tolist() == ["date", "mentions", "sentiment"]
    assert pd.api.types.is_datetime64_any_dtype(df["date"])
    assert df["date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2026-12-08",
        "2026-12-09",
        "2026-12-10",
    ]
    assert df["mentions"].tolist() == [1184, 1240, 990]
    assert df["sentiment"].tolist() == [61.5, 58.0, 64.25]
    assert df["sentiment"].dtype == "float64"


def test_get_daily_sends_expected_requests(mocker, client):
    fake = _fake_urlopen(
        {
            "mentions": _payload("mentions", [("2026-12-08", 5)]),
            "index": _payload("index", [("2026-12-08", 50.0)]),
        }
    )
    mocker.patch(URLOPEN, fake)

    client.get_daily("EUR-USD", asset_class="forex", days=30)

    assert len(fake.calls) == 2
    kinds = set()
    for request in fake.calls:
        url = urlparse(request.full_url)
        query = parse_qs(url.query)
        assert f"{url.scheme}://{url.netloc}{url.path}" == (
            "https://api.assetfeed.com/api/v2/get_chart_data"
        )
        assert request.get_method() == "GET"
        assert request.get_header("X-api-token") == KEY
        assert query["class"] == ["forex"]
        assert query["identifier"] == ["EUR-USD"]
        assert query["days"] == ["30"]
        kinds.add(query["kind"][0])
    assert kinds == {"mentions", "index"}


def test_get_daily_joins_on_date(mocker, client):
    # The two series do not cover the same days; rows are matched by date, not
    # by position, and the days missing on one side stay missing.
    fake = _fake_urlopen(
        {
            "mentions": _payload(
                "mentions", [("2026-12-09", 20), ("2026-12-08", 10), ("2026-12-10", 30)]
            ),
            "index": _payload("index", [("2026-12-10", 70.0), ("2026-12-09", 55.0)]),
        }
    )
    mocker.patch(URLOPEN, fake)

    df = client.get_daily("AAPL")

    assert df["date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2026-12-08",
        "2026-12-09",
        "2026-12-10",
    ]
    assert df["mentions"].tolist() == [10, 20, 30]
    assert np.isnan(df.loc[0, "sentiment"])
    assert df.loc[1, "sentiment"] == 55.0
    assert df.loc[2, "sentiment"] == 70.0


def test_get_daily_keeps_null_index_as_missing(mocker, client):
    fake = _fake_urlopen(
        {
            "mentions": _payload("mentions", [("2026-12-08", 3), ("2026-12-09", 4)]),
            "index": _payload("index", [("2026-12-08", None), ("2026-12-09", 48.0)]),
        }
    )
    mocker.patch(URLOPEN, fake)

    df = client.get_daily("AAPL")

    assert len(df) == 2
    assert np.isnan(df.loc[0, "sentiment"])
    assert df.loc[1, "sentiment"] == 48.0
    assert df["mentions"].tolist() == [3, 4]


def test_get_daily_accepts_plural_and_mixed_case_class(mocker, client):
    fake = _fake_urlopen(
        {
            "mentions": _payload("mentions", [("2026-12-08", 3)]),
            "index": _payload("index", [("2026-12-08", 40.0)]),
        }
    )
    mocker.patch(URLOPEN, fake)

    client.get_daily("gold", asset_class="Commodities")

    classes = {parse_qs(urlparse(r.full_url).query)["class"][0] for r in fake.calls}
    assert classes == {"commodity"}


def test_api_key_from_environment(mocker, monkeypatch):
    monkeypatch.setenv("ASSETFEED_API_KEY", "env-key")
    fake = _fake_urlopen(
        {
            "mentions": _payload("mentions", [("2026-12-08", 3)]),
            "index": _payload("index", [("2026-12-08", 40.0)]),
        }
    )
    mocker.patch(URLOPEN, fake)

    AssetFeedData().get_daily("AAPL")

    assert fake.calls[0].get_header("X-api-token") == "env-key"


def test_explicit_key_wins_over_environment(mocker, monkeypatch):
    monkeypatch.setenv("ASSETFEED_API_KEY", "env-key")
    fake = _fake_urlopen(
        {
            "mentions": _payload("mentions", [("2026-12-08", 3)]),
            "index": _payload("index", [("2026-12-08", 40.0)]),
        }
    )
    mocker.patch(URLOPEN, fake)

    AssetFeedData(api_key="explicit").get_daily("AAPL")

    assert fake.calls[0].get_header("X-api-token") == "explicit"


@pytest.mark.parametrize("key", [None, "", "   "])
def test_missing_api_key_raises(key):
    with pytest.raises(ValueError, match="ASSETFEED_API_KEY"):
        AssetFeedData(api_key=key)


def test_invalid_timeout_raises():
    with pytest.raises(ValueError, match="timeout"):
        AssetFeedData(api_key=KEY, timeout=0)


@pytest.mark.parametrize(
    "code, expected",
    [
        (401, "the API key was not accepted"),
        (403, "cannot use the data"),
        (422, "no mentions data"),
        (429, "too many requests"),
        (500, "HTTP 500"),
    ],
)
def test_http_errors_are_explained(mocker, client, code, expected):
    fake = _fake_urlopen({"mentions": _http_error(code), "index": _http_error(code)})
    mocker.patch(URLOPEN, fake)

    with pytest.raises(AssetFeedError, match=expected) as info:
        client.get_daily("AAPL")

    assert info.value.status_code == code
    assert KEY not in str(info.value)


@pytest.mark.parametrize(
    "code, error_code, days, expected",
    [
        (403, "tier_restricted", 30, "does not include 30 days.*Use days=7"),
        (403, "tier_restricted", 7, "does not include this data"),
        (429, "credits_exhausted", 7, "no requests left.*after 2026-12-20"),
        (429, "insufficient_credits", 7, "no requests left"),
        (429, "member_limit_reached", 7, "no requests left"),
        (402, "insufficient_credits", 7, "no requests left"),
        (429, "rate_limited", 7, "too many requests in a short time"),
    ],
)
def test_refusals_say_what_to_do(mocker, client, code, error_code, days, expected):
    body = {
        "success": False,
        "error": {
            "code": error_code,
            "message": "SERVER WORDING",
            "resets_at": "2026-12-20T00:00:00Z",
        },
    }
    fake = _fake_urlopen(
        {"mentions": _http_error(code, body), "index": _http_error(code, body)}
    )
    mocker.patch(URLOPEN, fake)

    with pytest.raises(AssetFeedError, match=expected) as info:
        client.get_daily("AAPL", days=days)

    assert info.value.status_code == code
    assert "SERVER WORDING" not in str(info.value)


@pytest.mark.parametrize(
    "answer",
    [
        {"success": True, "data": {"series": []}},
        {"success": True, "data": {}},
        {"success": True, "data": None},
        {"success": True},
    ],
)
def test_empty_response_raises(mocker, client, answer):
    fake = _fake_urlopen({"mentions": answer, "index": answer})
    mocker.patch(URLOPEN, fake)

    with pytest.raises(AssetFeedError, match="no mentions data"):
        client.get_daily("AAPL")


def test_empty_index_series_raises(mocker, client):
    fake = _fake_urlopen(
        {
            "mentions": _payload("mentions", [("2026-12-08", 3)]),
            "index": _payload("index", []),
        }
    )
    mocker.patch(URLOPEN, fake)

    with pytest.raises(AssetFeedError, match="no index data"):
        client.get_daily("AAPL")


def test_unsuccessful_payload_raises(mocker, client):
    answer = {"success": False, "error": {"code": "bad", "message": "Bad request"}}
    fake = _fake_urlopen({"mentions": answer, "index": answer})
    mocker.patch(URLOPEN, fake)

    with pytest.raises(AssetFeedError, match="Bad request"):
        client.get_daily("AAPL")


def test_non_json_response_raises(mocker, client):
    fake = _fake_urlopen({"mentions": b"<html>oops</html>", "index": b"<html>"})
    mocker.patch(URLOPEN, fake)

    with pytest.raises(AssetFeedError, match="not JSON"):
        client.get_daily("AAPL")


def test_malformed_series_raises(mocker, client):
    bad = {"success": True, "data": {"series": [{"value": 1}]}}
    fake = _fake_urlopen({"mentions": bad, "index": bad})
    mocker.patch(URLOPEN, fake)

    with pytest.raises(AssetFeedError, match="unexpected format"):
        client.get_daily("AAPL")


def test_network_error_raises(mocker, client):
    err = URLError("connection refused")
    fake = _fake_urlopen({"mentions": err, "index": err})
    mocker.patch(URLOPEN, fake)

    with pytest.raises(AssetFeedError, match="Could not reach AssetFeed"):
        client.get_daily("AAPL")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"symbol": ""},
        {"symbol": "   "},
        {"symbol": None},
        {"symbol": "AAPL", "asset_class": "bonds"},
        {"symbol": "AAPL", "asset_class": None},
        {"symbol": "AAPL", "days": 0},
        {"symbol": "AAPL", "days": 5},
        {"symbol": "AAPL", "days": -7},
        {"symbol": "AAPL", "days": 30.0},
        {"symbol": "AAPL", "days": "30"},
        {"symbol": "AAPL", "days": True},
    ],
)
def test_invalid_parameters_raise_before_any_request(mocker, client, kwargs):
    urlopen = mocker.patch(URLOPEN)

    with pytest.raises(ValueError):
        client.get_daily(**kwargs)

    urlopen.assert_not_called()


def test_documented_choices_are_accepted(mocker, client):
    fake = _fake_urlopen(
        {
            "mentions": _payload("mentions", [("2026-12-08", 3)]),
            "index": _payload("index", [("2026-12-08", 40.0)]),
        }
    )
    mocker.patch(URLOPEN, fake)

    for asset_class in ASSET_CLASSES:
        for days in ALLOWED_DAYS:
            assert len(client.get_daily("X", asset_class, days)) == 1


def _seven_day_urlopen():
    """Answer like a key limited to 7 days: a longer window is refused, and the
    newest point is the day before yesterday."""
    calls = []

    def fake(request, timeout=None):
        calls.append(request)
        query = parse_qs(urlparse(request.full_url).query)
        days = int(query["days"][0])
        if days > 7:
            raise _http_error(403, {"error": {"code": "tier_restricted"}})
        last = date.today() - timedelta(days=2)
        points = [
            ((last - timedelta(days=days - 1 - i)).isoformat(), 40 + i)
            for i in range(days)
        ]
        return _Response(_payload(query["kind"][0], points))

    fake.calls = calls
    return fake


def test_default_call_needs_no_more_than_seven_days(mocker, client):
    mocker.patch(URLOPEN, _seven_day_urlopen())

    df = client.get_daily("AAPL")

    assert len(df) == 7
    assert df["date"].iloc[-1].date() == date.today() - timedelta(days=2)


def test_repeated_call_is_answered_from_memory(mocker, client):
    fake = _seven_day_urlopen()
    mocker.patch(URLOPEN, fake)

    first = client.get_daily("AAPL")
    first.loc[0, "mentions"] = 999999
    second = client.get_daily("AAPL")

    assert len(fake.calls) == 2
    assert second.loc[0, "mentions"] == 40


def test_memory_is_per_query_and_expires(mocker, client):
    fake = _seven_day_urlopen()
    mocker.patch(URLOPEN, fake)
    clock = mocker.patch("bbstrader.models.assetfeed.time.monotonic")

    clock.return_value = 1000.0
    client.get_daily("AAPL")
    client.get_daily("MSFT")
    assert len(fake.calls) == 4

    clock.return_value = 1000.0 + CACHE_SECONDS + 1
    client.get_daily("AAPL")
    assert len(fake.calls) == 6
