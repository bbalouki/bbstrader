import json
from datetime import datetime, timedelta
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import pytest

from examples.news_coverage import news_coverage


def _reply(status=200, items=None):
    reply = Mock(status=status)
    reply.read.return_value = json.dumps({"results": items}).encode()
    return reply


@pytest.fixture
def connection(monkeypatch):
    monkeypatch.setenv("ALPHAI_API_KEY", "example")
    with patch("examples.news_coverage.HTTPSConnection") as factory:
        yield factory.return_value


def test_zero_empty_and_missing_are_distinct(connection):
    story = {"story_id": "123", "original": {"title": "Earnings released"}}
    connection.getresponse.side_effect = [
        _reply(items=[story, story]),
        _reply(items=[]),
        _reply(429),
    ]
    score = Mock(return_value=0.0)
    df = news_coverage(["aaa", "AAA", "BBB", "CCC", "DDD"], score)
    assert df.ticker.tolist() == ["AAA", "BBB", "CCC", "DDD"]
    assert df.status.tolist() == ["ok", "no_news", "http_429", "skipped"]
    assert df.n_stories[:2].tolist() == [1, 0]
    assert df.n_stories[2:].isna().all()
    assert df.sentiment[0] == 0.0
    assert df.sentiment[1:].isna().all()
    score.assert_called_once_with(["Earnings released"])
    assert connection.request.call_count == 3
    first = connection.request.call_args_list[0]
    params = parse_qs(urlsplit(first.args[1]).query)
    assert params["symbol"] == ["AAA"]
    assert params["collapse"] == ["story"]
    assert params["page_size"] == ["20"]
    assert datetime.fromisoformat(params["to_date"][0]) - datetime.fromisoformat(
        params["from_date"][0]
    ) == timedelta(days=1)
    assert "example" not in first.args[1]
    assert first.kwargs["headers"]["Authorization"] == "Bearer example"


def test_scores_one_headline_per_story(connection):
    connection.getresponse.return_value = _reply(
        items=[
            {"story_id": "1", "original": {"title": "Earnings rise"}},
            {"story_id": "1", "original": {"title": "Another report on earnings"}},
            {"story_id": "2", "original": {"title": "Board changes"}},
        ]
    )
    score = Mock(return_value=0.25)
    row = news_coverage(["ABC"], score).iloc[0]
    score.assert_called_once_with(["Earnings rise", "Board changes"])
    assert row.n_stories == 2
    assert row.status == "ok" and row.sentiment == 0.25


@pytest.mark.parametrize(
    "failure", [TimeoutError(), _reply(items=[{}]), _reply(items={})]
)
def test_bad_response_is_not_an_empty_sample(connection, failure):
    connection.getresponse.side_effect = [failure]
    row = news_coverage(["ABC"], Mock()).iloc[0]
    assert row.status == "fetch_error"
    assert pd.isna(row.sentiment) and pd.isna(row.n_stories)
    connection.close.assert_called_once()


def test_no_key_means_no_call(connection, monkeypatch):
    monkeypatch.delenv("ALPHAI_API_KEY")
    with pytest.raises(ValueError, match="ALPHAI_API_KEY"):
        news_coverage(["ABC"], Mock())
    connection.request.assert_not_called()


@pytest.mark.parametrize(
    "score",
    [
        Mock(side_effect=LookupError("model unavailable")),
        Mock(return_value=float("nan")),
        Mock(return_value=False),
    ],
)
def test_scoring_error_preserves_sample_size(connection, score):
    story = {"story_id": "123", "original": {"title": "Earnings released"}}
    connection.getresponse.return_value = _reply(items=[story])
    row = news_coverage(["ABC"], score).iloc[0]
    assert row.status == "score_error"
    assert row.n_stories == 1
    assert pd.isna(row.sentiment)
