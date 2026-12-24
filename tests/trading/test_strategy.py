from types import SimpleNamespace

import pytest

from bbstrader.trading.strategy import LiveStrategy

LONG, SHORT = 0, 1


@pytest.mark.parametrize(
    ("position", "bid", "ask", "expected"),
    [
        (LONG, 101.0, 101.5, True),
        (LONG, 100.5, 101.5, False),
        (SHORT, 98.5, 99.0, True),
        (SHORT, 98.5, 99.5, False),
    ],
)
def test_exit_uses_the_price_the_position_closes_at(position, bid, ask, expected):
    strategy = SimpleNamespace(
        account=SimpleNamespace(
            get_tick_info=lambda asset: SimpleNamespace(bid=bid, ask=ask)
        ),
        max_trades={"EURUSD": 1},
        calculate_pct_change=lambda current, entry: (current - entry) / entry * 100,
    )

    result = LiveStrategy.exit_positions(strategy, position, [100.0], "EURUSD", th=1.0)

    assert result is expected
