# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.4.0]

### Added

- Optional `examples/news_coverage.py` separates a zero headline sentiment score from
  empty samples and failed requests using grouped AlphAI stories and the local NLP model.
- Institutional-grade repository scaffolding: issue templates, pull request template,
  `CODEOWNERS`, `dependabot.yml`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`.
- Python documentation is now built with [MkDocs](https://www.mkdocs.org/) (Material theme +
  `mkdocstrings`) and published to GitHub Pages, replacing the previous Sphinx/Read the Docs
  setup.
- Dedicated `lint`, `tests`, and `docs` CI workflows with status badges in the README.
- `models.assetfeed`: optional `AssetFeedData` source that returns daily mentions and a
  sentiment index per symbol from the AssetFeed API as a pandas DataFrame (requires your own
  AssetFeed API key; no new dependencies).

### Changed

- Read the Docs is no longer used for Python API documentation; see
  <https://bbalouki.github.io/bbstrader/> instead.
- The project is now in maintenance mode: bugs are fixed and contributions are reviewed, but the
  maintainer does not develop new features.
- Without the `MetaTrader5` package, `bbstrader` can still be imported on every platform, but
  calling MetaTrader 5 now raises a `RuntimeError` instead of silently returning a mock object.
- An order that times out is no longer resent automatically, because the server may already have
  filled it. Check the terminal before sending it again.
- The `mt5` and `all` extras install `MetaTrader5` on Windows only, so `bbstrader[all]` can be
  installed on Linux and macOS.
- Packages that `bbstrader` imports directly (`certifi`, `loguru`, `matplotlib`, `Pillow`, `pytz`,
  `requests`, `scipy`) are now declared. `ipython`, `pybind11` and `python-dotenv` are no longer
  installed.
- Wheels are now built and tested for Python 3.14.
- One `TradeCopier` serves its destination accounts in turn, because a process can hold only one
  terminal connection. Use `--multiprocess`, or the GUI, to copy to several accounts in parallel.
- `TradeCopier.process_all_orders` and `process_all_positions` no longer accept `max_workers`.

### Deprecated

- `btengine.backtest.run_backtest_with`: use `run_backtest` instead.

### Fixed

- The trade copier copies trades again. Since 2.0.7 every copy failed before an order was sent.
- The trade copier no longer treats an account that cannot be read as an empty one, which could
  have closed every copied trade or copied them all twice.
- The trade copier no longer copies a pending order twice when it is triggered.
- The trade copier no longer sends volumes and comments that MetaTrader 5 refuses.
- Market orders from `Trade` and the trade copier now buy at the ask and sell at the bid. The
  break-even check and `LiveStrategy.exit_positions` also use the price at which the position closes.
- `Trade` retries an order or a close request the first time the connection is lost. Previously the
  first failure was only logged.
- `run_backtest_with("bbstrader", ...)` no longer fails with a `TypeError`.
- The command line no longer needs `tkinter` unless the copier GUI is opened.
- The duplicate `mt5` and `MT5` extras, which recent versions of `uv` reject. `bbstrader[MT5]`
  still works.

### Security

- The trade copier no longer writes the password of the destination account to its log when an
  action fails. If you used the copier, check `~/.bbstrader/logs/copier.log` and change any
  password that appears there.

### Fixed

- `models.assetfeed`: `get_daily()` now asks for 7 days by default, the longest window every
  AssetFeed key covers, and reuses an answer for six hours.

## [2.3.0]

### Added

- `btengine` research and realism stack:
  - `analytics`: historical & parametric VaR/CVaR, Monte Carlo equity-curve confidence bands,
    volatility-regime detection, and factor/beta exposure.
  - `optimize`: parallel parameter sweeps and walk-forward evaluation.
  - `overfitting`: deflated/probabilistic Sharpe ratio, PBO via CSCV, and combinatorial purged
    cross-validation.
  - `friction`: pluggable slippage, market impact, commissions, partial fills, latency, and
    per-bar swap/overnight funding costs.
  - `catalog`: cached, Parquet-backed data catalog (falls back to CSV without `pyarrow`).
  - `vectorized`: vectorized research fast-path (`vectorized_backtest(...)`) for fast
    hypothesis testing across full history.
  - `templates`: ready-made trend / mean-reversion / breakout strategy templates.
  - `timeframe`: on-the-fly higher-timeframe (HTF) resampling.
  - `experiment`: experiment/results store persisting parameters, metrics, and equity curves.
- `core/broker`: venue-neutral `Broker` execution abstraction with an in-memory `PaperBroker`.
- `core/indicators`: built-in vectorized SMA, EMA, RSI, ATR, Bollinger Bands, MACD, and z-score.
- Multi-strategy support over a shared portfolio and multi-timeframe feeds in `btengine`.
- Doxygen-based C++ documentation workflow with automatic GitHub Pages deployment.
- Reproducible benchmark suite for the backtesting engine (`benchmarks/`).

### Changed

- Lean core install: the base `pip install bbstrader` no longer pulls the NLP/social/viz
  stacks by default; install `bbstrader[nlp]`, `bbstrader[social]`, `bbstrader[viz]`, or
  `bbstrader[all]` as needed.

## Earlier releases

See [GitHub Releases](https://github.com/bbalouki/bbstrader/releases) for the full history of
versions prior to 2.3.0.

[Unreleased]: https://github.com/bbalouki/bbstrader/compare/v2.4.0...HEAD
[2.4.0]: https://github.com/bbalouki/bbstrader/compare/v2.3.0...v2.4.0
[2.3.0]: https://github.com/bbalouki/bbstrader/releases/tag/v2.3.0
