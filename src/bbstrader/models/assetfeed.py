"""
Overview
========

An optional data source that returns daily mention counts and a sentiment index for an
asset from the `AssetFeed <https://assetfeed.com/market-data/api?utm_source=github&utm_medium=pr&utm_campaign=integrations&utm_content=bbstrader>`_ API as a pandas
``DataFrame``. The numbers can be used next to the text-based models in
``bbstrader.models.nlp``, for example as a feature in a strategy or a research notebook.

The module only uses the Python standard library and pandas, so it adds no new
dependency. A personal AssetFeed API key is required: pass it as ``api_key`` or set the
``ASSETFEED_API_KEY`` environment variable.

Example
=======

>>> from bbstrader.models.assetfeed import AssetFeedData
>>> data = AssetFeedData()  # reads ASSETFEED_API_KEY
>>> df = data.get_daily("AAPL", asset_class="stock")
>>> df.columns.tolist()
['date', 'mentions', 'sentiment']

Notes
=====

``sentiment`` is the AssetFeed Sentiment Index on a 0-100 scale. Days without an index
value are kept as missing values (``NaN``) and are not filled. By default 7 days are
requested. A longer window works only if your key covers it. The data can be delayed, so
the newest row may be the day before yesterday. An answer is reused for a few hours.
"""

import json
import os
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

__all__ = [
    "AssetFeedData",
    "AssetFeedError",
    "ASSET_CLASSES",
    "ALLOWED_DAYS",
    "CACHE_SECONDS",
]

API_URL = "https://api.assetfeed.com/api/v2/get_chart_data"
API_KEY_ENV = "ASSETFEED_API_KEY"

#: Values accepted by the API for the ``class`` parameter.
ASSET_CLASSES = ("stock", "etf", "forex", "commodity", "crypto")

#: Window lengths (in days) accepted by the API.
ALLOWED_DAYS = (3, 7, 14, 30, 90, 180, 365)

#: Window asked for when ``days`` is not given.
DEFAULT_DAYS = 7

# Error codes that mean the key has no requests left.
_NO_REQUESTS_LEFT = (
    "credits_exhausted",
    "insufficient_credits",
    "member_limit_reached",
)

#: How long an :class:`AssetFeedData` object reuses an answer for the same query.
CACHE_SECONDS = 6 * 60 * 60

# Plural spellings that are accepted for convenience and mapped to the API values.
_CLASS_ALIASES = {"stocks": "stock", "etfs": "etf", "commodities": "commodity"}


class AssetFeedError(RuntimeError):
    """Raised when the AssetFeed API cannot be reached or returns an error.

    Attributes:
        status_code: The HTTP status code of the response, if there was one.
    """

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class AssetFeedData(object):
    """Fetch daily mentions and sentiment for an asset from the AssetFeed API.

    Args:
        api_key: Your AssetFeed API key. If omitted, the ``ASSETFEED_API_KEY``
            environment variable is used.
        timeout: Timeout in seconds for each HTTP request.

    Raises:
        ValueError: If no API key is available or ``timeout`` is not positive.
    """

    def __init__(self, api_key: str | None = None, timeout: float = 30.0) -> None:
        key = (api_key or os.environ.get(API_KEY_ENV) or "").strip()
        if not key:
            raise ValueError(
                "An AssetFeed API key is required. Pass api_key=... or set the "
                f"{API_KEY_ENV} environment variable."
            )
        if timeout <= 0:
            raise ValueError("timeout must be a positive number of seconds.")
        self._api_key = key
        self.timeout = timeout
        self._cache: dict[tuple[str, str, int], tuple[float, pd.DataFrame]] = {}

    def get_daily(
        self, symbol: str, asset_class: str = "stock", days: int = DEFAULT_DAYS
    ) -> pd.DataFrame:
        """Return daily mentions and sentiment for one asset.

        Two requests are made (``mentions`` and ``index``) and the results are joined
        on the date. The same query on the same object is answered from memory for
        :data:`CACHE_SECONDS`.

        Args:
            symbol: Asset identifier as used by AssetFeed: a ticker for stocks and
                ETFs (``"AAPL"``), a pair for forex (``"EUR-USD"``), or a slug for
                crypto and commodities (``"bitcoin"``).
            asset_class: One of ``"stock"``, ``"etf"``, ``"forex"``, ``"commodity"``
                or ``"crypto"`` (case-insensitive; ``"stocks"`` and ``"commodities"``
                are also accepted).
            days: Number of days of history. One of 3, 7, 14, 30, 90, 180 or 365.
                Defaults to 7; a longer window works only if your key covers it.

        Returns:
            A DataFrame with the columns ``date`` (datetime64, one row per UTC day,
            ascending), ``mentions`` (nullable integer) and ``sentiment`` (float,
            0-100). Days for which AssetFeed has no value stay missing.

        Raises:
            ValueError: If ``symbol``, ``asset_class`` or ``days`` is invalid.
            AssetFeedError: If the request fails, the key is rejected, or the API
                returns no data for the asset.
        """
        symbol = self._check_symbol(symbol)
        asset_class = self._check_asset_class(asset_class)
        days = self._check_days(days)

        query = (symbol, asset_class, days)
        cached = self._cache.get(query)
        if cached and time.monotonic() - cached[0] < CACHE_SECONDS:
            return cached[1].copy()

        mentions = self._fetch_series(symbol, asset_class, "mentions", days)
        index = self._fetch_series(symbol, asset_class, "index", days)

        try:
            frame = pd.concat(
                {"mentions": mentions, "sentiment": index}, axis=1, sort=False
            )
            frame = frame.sort_index()
            frame.index.name = "date"
            frame = frame.reset_index()
            frame["mentions"] = frame["mentions"].astype("Int64")
        except (TypeError, ValueError) as exc:
            raise AssetFeedError(
                f"AssetFeed returned values that could not be read for {symbol!r}."
            ) from exc
        self._cache[query] = (time.monotonic(), frame)
        return frame.copy()

    @staticmethod
    def _check_symbol(symbol: str) -> str:
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError("symbol must be a non-empty string.")
        return symbol.strip()

    @staticmethod
    def _check_asset_class(asset_class: str) -> str:
        if not isinstance(asset_class, str):
            raise ValueError(f"asset_class must be one of {ASSET_CLASSES}.")
        value = asset_class.strip().lower()
        value = _CLASS_ALIASES.get(value, value)
        if value not in ASSET_CLASSES:
            raise ValueError(
                f"Unknown asset_class {asset_class!r}. Use one of {ASSET_CLASSES}."
            )
        return value

    @staticmethod
    def _check_days(days: int) -> int:
        # bool is a subclass of int, but True/False is never a meaningful window.
        if isinstance(days, bool) or not isinstance(days, int):
            raise ValueError(f"days must be an integer, one of {ALLOWED_DAYS}.")
        if days not in ALLOWED_DAYS:
            raise ValueError(f"days must be one of {ALLOWED_DAYS}, got {days}.")
        return days

    def _fetch_series(
        self, symbol: str, asset_class: str, kind: str, days: int
    ) -> pd.Series:
        """Request one series and return it as a float Series indexed by date."""
        params = {
            "class": asset_class,
            "identifier": symbol,
            "kind": kind,
            "days": days,
        }
        payload = self._request(params, symbol, kind)

        data = payload.get("data")
        points = data.get("series") if isinstance(data, dict) else None
        if not points:
            raise AssetFeedError(
                f"AssetFeed returned no {kind} data for {symbol!r} "
                f"({asset_class}, {days} days)."
            )

        try:
            dates = pd.to_datetime([p["date"] for p in points])
            values = pd.to_numeric(
                pd.Series([p.get("value") for p in points], dtype="object"),
                errors="raise",
            ).astype("float64")
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise AssetFeedError(
                f"AssetFeed returned a {kind} series in an unexpected format."
            ) from exc

        series = pd.Series(values.to_numpy(), index=dates, name=kind)
        # Keep the last value if a date is ever repeated, so the join stays unique.
        return series[~series.index.duplicated(keep="last")]

    def _request(self, params: dict[str, Any], symbol: str, kind: str) -> dict:
        """Perform one GET request and return the decoded JSON payload."""
        request = Request(
            f"{API_URL}?{urlencode(params)}",
            headers={
                "X-Api-Token": self._api_key,
                "Accept": "application/json",
                "User-Agent": "bbstrader",
            },
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = response.read()
        except HTTPError as exc:
            raise AssetFeedError(
                self._http_error_message(exc, symbol, kind, params["days"]), exc.code
            ) from None
        except URLError as exc:
            raise AssetFeedError(f"Could not reach AssetFeed: {exc.reason}") from exc
        except OSError as exc:  # e.g. a timeout while reading the response
            raise AssetFeedError(f"Could not reach AssetFeed: {exc}") from exc

        try:
            payload = json.loads(body)
        except ValueError as exc:
            raise AssetFeedError(
                "AssetFeed returned a response that is not JSON."
            ) from exc
        if not isinstance(payload, dict):
            raise AssetFeedError("AssetFeed returned an unexpected response.")
        if payload.get("success") is False:
            raise AssetFeedError(
                f"AssetFeed reported an error: {self._detail(payload) or 'unknown'}."
            )
        return payload

    @staticmethod
    def _detail(payload: Any) -> str:
        """Extract the error message from a decoded API error payload, if any."""
        if not isinstance(payload, dict):
            return ""
        error = payload.get("error")
        if isinstance(error, dict):
            return str(error.get("message") or "")
        return str(error or payload.get("message") or "")

    @classmethod
    def _http_error_message(
        cls, exc: HTTPError, symbol: str, kind: str, days: int
    ) -> str:
        """Say what happened and what to do, for the given failed response."""
        try:
            raw = exc.read().decode("utf-8", errors="replace")
        except Exception:
            raw = ""
        try:
            payload = json.loads(raw)
            detail = cls._detail(payload)
        except ValueError:
            payload, detail = None, raw.strip()[:200]
        error = payload.get("error") if isinstance(payload, dict) else None
        error = error if isinstance(error, dict) else {}
        code = error.get("code")

        if exc.code == 401:
            return (
                "AssetFeed: the API key was not accepted (HTTP 401). Check the key "
                f"passed as api_key or set in {API_KEY_ENV}."
            )
        if exc.code == 403 and code == "tier_restricted":
            if days > DEFAULT_DAYS:
                return (
                    f"AssetFeed: this key does not include {days} days (HTTP 403). "
                    f"Use days={DEFAULT_DAYS} or fewer."
                )
            return "AssetFeed: this key does not include this data (HTTP 403)."
        if exc.code == 403:
            return (
                "AssetFeed: this account cannot use the data right now (HTTP 403). "
                "Check the account at assetfeed.com."
            )
        if exc.code == 402 or (exc.code == 429 and code in _NO_REQUESTS_LEFT):
            resets_at = str(error.get("resets_at") or "")[:10]
            when = f" after {resets_at}" if resets_at else " later"
            return (
                f"AssetFeed: this key has no requests left for now (HTTP {exc.code}). "
                f"Try again{when}."
            )
        if exc.code == 429:
            return (
                "AssetFeed: too many requests in a short time (HTTP 429). "
                "Wait and try again."
            )

        suffix = f": {detail}" if detail else ""
        if exc.code == 422:
            return f"AssetFeed has no {kind} data for {symbol!r} (HTTP 422){suffix}."
        return f"AssetFeed request failed (HTTP {exc.code}){suffix}."
