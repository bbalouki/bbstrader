from types import SimpleNamespace
from unittest.mock import MagicMock, create_autospec, patch

import pytest

from bbstrader.core.strategy import TradeAction, TradeSignal
from bbstrader.metatrader.trade import Trade
from bbstrader.trading.execution import MT5, Mt5ExecutionEngine

SYMBOL = "EURUSD"
EXPERT_ID = 7
MONDAY = "monday"
NO_POSITIONS = {SYMBOL: None}


@pytest.fixture
def trade():
    """A `Trade` double that is allowed to trade and holds no position."""
    trade = create_autospec(Trade, instance=True)
    trade.symbol = SYMBOL
    trade.expert_id = EXPERT_ID
    trade.expert_name = "expert"
    trade.version = "1.0"
    trade.dailydd = 1.0
    trade.retcodes = []
    trade.rm = MagicMock()
    trade.rm.max_trade.return_value = 2
    trade.trading_time.return_value = True
    trade.days_end.return_value = False
    return trade


@pytest.fixture
def connection():
    with patch("bbstrader.trading.execution.check_mt5_connection") as connection:
        yield connection


@pytest.fixture
def make_engine(trade, connection):
    def build(**options):
        settings = {
            "auto_trade": True,
            "use_trade_time": False,
            "debug_mode": True,
            "strategy_name": "test",
            "shutdown_event": MagicMock(),
        } | options
        return Mt5ExecutionEngine([SYMBOL], {SYMBOL: trade}, MagicMock(), **settings)

    return build


def handle(engine, action, today=MONDAY, buys=NO_POSITIONS, sells=NO_POSITIONS, **kw):
    signal = TradeSignal(id=EXPERT_ID, symbol=SYMBOL, action=action, **kw)
    engine._handle_all_signals(today, [signal], buys, sells)


@pytest.mark.parametrize(
    ("action", "method", "order_type"),
    [
        (TradeAction.BUY, "open_buy_position", "BMKT"),
        (TradeAction.LONG, "open_buy_position", "BMKT"),
        (TradeAction.SELL, "open_sell_position", "SMKT"),
        (TradeAction.SHORT, "open_sell_position", "SMKT"),
        (TradeAction.BLMT, "open_buy_position", "BLMT"),
        (TradeAction.SSTP, "open_sell_position", "SSTP"),
    ],
)
def test_entry_signal_opens_matching_order(
    make_engine, trade, action, method, order_type
):
    handle(make_engine(), action, price=1.1, sl=1.0, tp=1.3)

    opened = getattr(trade, method)
    opened.assert_called_once()
    sent = opened.call_args.kwargs
    assert sent["action"] == order_type
    assert sent["id"] == EXPERT_ID
    assert (sent["price"], sent["sl"], sent["tp"]) == (1.1, 1.0, 1.3)
    other = {"open_buy_position", "open_sell_position"} - {method}
    getattr(trade, other.pop()).assert_not_called()


@pytest.mark.parametrize(
    ("action", "method", "target"),
    [
        (TradeAction.EXIT_LONG, "close_positions", "buy"),
        (TradeAction.EXIT_SHORT, "close_positions", "sell"),
        (TradeAction.EXIT_ALL_POSITIONS, "close_positions", "all"),
        (TradeAction.EXIT_ALL_ORDERS, "close_orders", "all"),
    ],
)
def test_exit_signal_closes_only_its_target(make_engine, trade, action, method, target):
    handle(make_engine(comment="bye"), action)

    getattr(trade, method).assert_called_once_with(target, id=EXPERT_ID, comment="bye")
    trade.open_buy_position.assert_not_called()
    trade.open_sell_position.assert_not_called()


def test_exit_signal_without_open_position_does_nothing(make_engine, trade):
    trade.get_current_buys.return_value = None

    handle(make_engine(), TradeAction.EXIT_LONG)

    trade.close_positions.assert_not_called()


def test_zero_daily_risk_blocks_entries_but_not_exits(make_engine, trade):
    trade.dailydd = 0
    engine = make_engine()

    handle(engine, TradeAction.BUY)
    handle(engine, TradeAction.EXIT_LONG)

    trade.open_buy_position.assert_not_called()
    trade.close_positions.assert_called_once()


@pytest.mark.parametrize(
    ("trading_time", "today"), [(False, MONDAY), (True, "saturday")]
)
def test_no_entry_outside_trading_hours_or_days(
    make_engine, trade, trading_time, today
):
    trade.trading_time.return_value = trading_time

    handle(make_engine(), TradeAction.BUY, today=today)

    trade.open_buy_position.assert_not_called()


def test_maximum_open_trades_blocks_only_that_side(make_engine, trade):
    engine = make_engine()
    engine.long_market, engine.short_market = engine._long_short_market(
        buys={SYMBOL: [1, 2]}, sells={SYMBOL: [3]}
    )

    handle(engine, TradeAction.BUY)
    handle(engine, TradeAction.SELL)

    trade.open_buy_position.assert_not_called()
    trade.open_sell_position.assert_called_once()


@pytest.mark.parametrize(
    "retcode", [MT5.TRADE_RETCODE_MARKET_CLOSED, MT5.TRADE_RETCODE_SHORT_ONLY]
)
def test_market_buy_is_skipped_after_blocking_retcode(make_engine, trade, retcode):
    trade.retcodes = [retcode]

    handle(make_engine(), TradeAction.BUY)

    trade.open_buy_position.assert_not_called()


@pytest.mark.parametrize(("answer", "opened"), [("yes", True), ("No", False)])
def test_manual_mode_asks_before_trading(make_engine, trade, answer, opened):
    engine = make_engine(auto_trade=False, prompt_callback=lambda prompt: answer)

    handle(engine, TradeAction.BUY)

    assert trade.open_buy_position.called is opened


def test_entry_waits_for_the_time_frame_when_already_in_position(make_engine, trade):
    engine = make_engine(use_trade_time=True, time_frame="15m")
    engine.time_intervals = 5
    holding = {SYMBOL: [1]}

    handle(engine, TradeAction.BUY, buys=holding)
    trade.open_buy_position.assert_not_called()

    engine.time_intervals = 15
    handle(engine, TradeAction.BUY, buys=holding)
    trade.open_buy_position.assert_called_once()


def test_no_signal_is_processed_without_a_connection(make_engine, trade, connection):
    engine = make_engine(debug_mode=False)
    connection.side_effect = ConnectionError("offline")

    handle(engine, TradeAction.BUY)

    trade.open_buy_position.assert_not_called()


def test_one_failing_signal_does_not_stop_the_others(make_engine, trade):
    engine = make_engine(debug_mode=False)
    trade.open_buy_position.side_effect = RuntimeError("rejected")
    signals = [
        SimpleNamespace(**vars(TradeSignal(id=EXPERT_ID, symbol=SYMBOL, action=action)))
        for action in (TradeAction.BUY, TradeAction.SELL)
    ]

    engine._handle_all_signals(MONDAY, signals, NO_POSITIONS, NO_POSITIONS)

    trade.open_sell_position.assert_called_once()


def test_weights_split_the_daily_risk(make_engine, trade):
    engine = make_engine(daily_risk=2.0)

    engine._update_risk({SYMBOL: 0.25})

    assert trade.dailydd == 0.5


def test_day_end_closes_positions_for_daily_strategies(make_engine, trade):
    trade.days_end.return_value = True
    engine = make_engine(period="day", period_end_action="break", comment="end")

    with pytest.raises(SystemExit):
        engine._handle_period_end_actions(MONDAY)

    trade.close_positions.assert_called_once_with(
        position_type="all", id=EXPERT_ID, comment="end"
    )


def test_run_trades_once_then_stops(make_engine, trade):
    engine = make_engine()
    engine.shutdown_event.is_set.side_effect = [False, True]
    trade.configure_mock(
        **{
            f"{name}.return_value": None
            for name in dir(Trade)
            if name.startswith("get_current_")
        }
    )
    engine.trading_days = [
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    ]  # fmt: skip
    engine.strategy.calculate_signals.return_value = [
        TradeSignal(id=EXPERT_ID, symbol=SYMBOL, action=TradeAction.BUY)
    ]
    engine.strategy.apply_risk_management.return_value = None

    with (
        patch("bbstrader.trading.execution.time.sleep"),
        patch("bbstrader.trading.execution.MT5"),
        patch.object(engine, "_handle_period_end_actions"),
    ):
        engine.run()

    trade.open_buy_position.assert_called_once()
