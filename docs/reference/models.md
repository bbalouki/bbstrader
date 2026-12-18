# bbstrader.models

Quant toolkit for signals and risk: NLP sentiment analysis / topic modeling, and portfolio
optimization.

## AssetFeed daily mentions and sentiment

`bbstrader.models.assetfeed.AssetFeedData` is an optional data source that returns, for one
symbol, the number of posts that mention an asset each day and the AssetFeed Sentiment Index
(0-100) as a pandas `DataFrame` with the columns `date`, `mentions` and `sentiment`. It covers
stocks, ETFs, forex, commodities and crypto, and can be used next to the text-based models in
`bbstrader.models.nlp`.

It needs your own AssetFeed API key, passed as `api_key` or set in the `ASSETFEED_API_KEY`
environment variable. No extra packages are required. The number of days of history you can
request depends on your plan.

```python
from bbstrader.models.assetfeed import AssetFeedData

data = AssetFeedData()  # reads ASSETFEED_API_KEY
df = data.get_daily("AAPL", asset_class="stock", days=30)
print(df.tail())
```

`asset_class` is one of `stock`, `etf`, `forex`, `commodity` or `crypto`, and `days` is one of
3, 7, 14, 30, 90, 180 or 365. Symbols follow AssetFeed's naming: a ticker for stocks and ETFs
(`AAPL`), a pair for forex (`EUR-USD`) and a slug for crypto and commodities (`bitcoin`). Days
without a sentiment value stay as `NaN`. Errors (missing or rejected key, no data for the
symbol, network problems) raise `AssetFeedError`; invalid arguments raise `ValueError`.

::: bbstrader.models
    options:
      show_submodules: true
