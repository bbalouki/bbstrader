"""Show which tickers have a measurable headline sentiment score.

With bbstrader[nlp,viz] installed, set ALPHAI_API_KEY in the environment and run
`python examples/news_coverage.py NVDA AMD`. The first run of SentimentAnalyzer
may download NLP resources. At most one request per ticker, up to 20 grouped stories
published in the last 24 hours. Counts refer to this sample only.

The local NLP model scores headlines. AlphAI supplies the grouping. A headline
can mention several companies, so the score reflects the tone of the coverage.
Use this as a current snapshot. Historical replay requires recording what the
client actually received, and when.
"""

import argparse
import json
import os
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from http.client import HTTPException, HTTPSConnection
from urllib.parse import urlencode

import pandas as pd


def _headlines(ticker: str, key: str, end: datetime) -> tuple[int, list[str]]:
    query = urlencode(
        {
            "symbol": ticker,
            "from_date": (end - timedelta(days=1)).isoformat(),
            "to_date": end.isoformat(),
            "collapse": "story",
            "page_size": 20,
        }
    )
    conn = HTTPSConnection("api.alphai.io", timeout=10)
    try:
        conn.request(
            "GET", f"/api/news/?{query}", headers={"Authorization": f"Bearer {key}"}
        )
        response = conn.getresponse()
        if response.status != 200:
            return response.status, []
        items = json.load(response)["results"]
    finally:
        conn.close()

    if not isinstance(items, list):
        raise ValueError("Expected a list of stories")
    stories = {}
    for item in items:
        story_id = item["story_id"]
        title = item["original"]["title"]
        if not isinstance(story_id, str) or not story_id.strip():
            raise ValueError("Missing story ID")
        if not isinstance(title, str) or not title.strip():
            raise ValueError("Missing headline")
        stories.setdefault(story_id, title)
    return 200, list(stories.values())


def news_coverage(
    tickers: list[str], score: Callable[[list[str]], float]
) -> pd.DataFrame:
    """Preserve zero scores, empty samples and failed requests as separate states."""
    key = os.getenv("ALPHAI_API_KEY", "").strip()
    if not key:
        raise ValueError("Set ALPHAI_API_KEY to your own API key")
    symbols = dict.fromkeys(t.strip().upper() for t in tickers)
    if "" in symbols:
        raise ValueError("Ticker cannot be blank")
    end = datetime.now(UTC)
    rows = []
    stopped = False
    for ticker in symbols:
        row = dict(ticker=ticker, n_stories=None, sentiment=None, status="skipped")
        rows.append(row)
        if stopped:
            continue
        try:
            status, titles = _headlines(ticker, key, end)
        except (HTTPException, OSError, TypeError, KeyError, ValueError):
            row["status"] = "fetch_error"
            continue
        if status != 200:
            row["status"] = f"http_{status}"
            stopped = status in (401, 403, 429)
            continue
        row["n_stories"] = len(titles)
        if not titles:
            row["status"] = "no_news"
            continue
        try:
            value = score(titles)
            if isinstance(value, bool) or not -1 <= value <= 1:
                raise ValueError("Invalid score")
        except (ValueError, TypeError, LookupError, RuntimeError, OSError):
            row["status"] = "score_error"
            continue
        row.update(status="ok", sentiment=value)

    return pd.DataFrame(
        rows, columns=["ticker", "n_stories", "sentiment", "status"]
    ).astype({"n_stories": "Int64", "sentiment": "Float64"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tickers", nargs="+")
    args = parser.parse_args()
    if not os.getenv("ALPHAI_API_KEY", "").strip():
        parser.error("Set ALPHAI_API_KEY before running this example.")

    from bbstrader.models.nlp import SentimentAnalyzer

    print(
        news_coverage(args.tickers, SentimentAnalyzer().analyze_sentiment).to_string(
            index=False
        )
    )
