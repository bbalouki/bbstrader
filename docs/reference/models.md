# bbstrader.models

Quant toolkit for signals and risk: NLP sentiment analysis / topic modeling, and portfolio
optimization.

## AssetFeed daily mentions and sentiment

`bbstrader.models.assetfeed.AssetFeedData` is an optional data source that returns, for one
symbol, the number of posts that mention an asset each day and the AssetFeed Sentiment Index
(0-100) as a pandas `DataFrame` with the columns `date`, `mentions` and `sentiment`. It covers
stocks, ETFs, forex, commodities and crypto, and can be used next to the text-based models in
`bbstrader.models.nlp`. See the [AssetFeed API page](https://assetfeed.com/market-data/api?utm_source=github&utm_medium=pr&utm_campaign=integrations&utm_content=bbstrader).

It needs your own AssetFeed API key, passed as `api_key` or set in the `ASSETFEED_API_KEY`
environment variable. No extra packages are required. By default 7 days are requested; a
longer window works only if your key covers it. The data can be delayed, so the newest row may
be the day before yesterday. The same query on one `AssetFeedData` object is answered from
memory for six hours. A refused request raises `AssetFeedError` with a message that says what
happened and what to do, for example that the key does not include that many days or has no
requests left for now.

```python
from bbstrader.models.assetfeed import AssetFeedData

data = AssetFeedData()  # reads ASSETFEED_API_KEY
df = data.get_daily("AAPL", asset_class="stock")
print(df.tail())
```

`asset_class` is one of `stock`, `etf`, `forex`, `commodity` or `crypto`, and `days` is one of
3, 7, 14, 30, 90, 180 or 365. Symbols follow AssetFeed's naming: a ticker for stocks and ETFs
(`AAPL`), a pair for forex (`EUR-USD`) and a slug for crypto and commodities (`bitcoin`). Days
without a sentiment value stay as `NaN`. Errors (missing or rejected key, no data for the
symbol, network problems) raise `AssetFeedError`; invalid arguments raise `ValueError`.

## Headline sentiment and sample size

With `bbstrader[nlp,viz]` installed, set `ALPHAI_API_KEY` in your environment to your own
AlphAI key. From the repository root, run `python examples/news_coverage.py NVDA AMD`.
The first run may download NLP resources.

The example requests one page of up to 20 grouped stories per ticker for the last 24 hours.
`SentimentAnalyzer.analyze_sentiment` averages the local VADER scores of their headlines.
A headline can cover several companies. The score describes the sample as a whole.

| Status | Story count | Sentiment |
| --- | --- | --- |
| `ok` | 1–20 | Mean score, including zero |
| `no_news` | 0 | Missing |
| `score_error` | Known | Missing |
| `fetch_error`, `http_*` or `skipped` | Missing | Missing |

HTTP 401, 403 or 429 stops further requests. Remaining tickers get `skipped`.

::: bbstrader.models
    options:
      show_submodules: true
