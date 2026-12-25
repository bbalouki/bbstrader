import unittest
from unittest.mock import MagicMock, patch
from datetime import datetime

import pytest

from bbstrader.btengine.backtest import BacktestEngine, run_backtest_with


class TestBacktestEngine(unittest.TestCase):
    def setUp(self):
        # Create mock classes with minimum expected interface
        self.symbol_list = ["FAKE"]
        self.initial_capital = 100000.0
        self.heartbeat = 0.0
        self.start_date = datetime(2020, 1, 1)

        self.mock_data_handler_cls = MagicMock()
        self.mock_strategy_cls = MagicMock()
        self.mock_execution_handler_cls = MagicMock()

        # Mock data_handler instance
        self.mock_data_handler = MagicMock()
        self.mock_data_handler.continue_backtest = False
        self.mock_data_handler.get_latest_bar_datetime.return_value = self.start_date
        self.mock_data_handler.update_bars.return_value = None

        # Strategy and portfolio mock
        self.mock_strategy = MagicMock()
        self.mock_strategy.check_pending_orders.return_value = None
        self.mock_strategy.get_update_from_portfolio.return_value = None

        self.mock_portfolio = MagicMock()
        self.mock_portfolio.all_holdings = [{"Total": self.initial_capital}]
        self.mock_portfolio.current_positions = {}
        self.mock_portfolio.current_holdings = {}

        self.mock_execution_handler = MagicMock()

        # Bind mock return values
        self.mock_data_handler_cls.return_value = self.mock_data_handler
        self.mock_strategy_cls.return_value = self.mock_strategy
        self.mock_execution_handler_cls.return_value = self.mock_execution_handler

    def test_backtest_engine_runs(self):
        engine = BacktestEngine(
            self.symbol_list,
            self.initial_capital,
            self.heartbeat,
            self.start_date,
            self.mock_data_handler_cls,
            self.mock_execution_handler_cls,
            self.mock_strategy_cls,
        )
        engine.portfolio = self.mock_portfolio

        result = engine.simulate_trading()
        self.assertTrue(hasattr(result, "__class__"))


def test_run_backtest_with_forwards_each_argument_once():
    arguments = {
        "symbol_list": ["FAKE"],
        "start_date": datetime(2020, 1, 1),
        "data_handler": MagicMock(),
        "strategy": MagicMock(),
        "initial_capital": 5000.0,
        "custom_option": 1,
    }

    with (
        patch("bbstrader.btengine.backtest.run_backtest", autospec=True) as run,
        pytest.deprecated_call(),
    ):
        result = run_backtest_with("bbstrader", **arguments)

    run.assert_called_once_with(**arguments)
    assert result is run.return_value


@pytest.mark.parametrize("engine", ["cerebro", "zipline"])
def test_run_backtest_with_rejects_unimplemented_engines(engine):
    with pytest.deprecated_call(), pytest.raises(NotImplementedError, match=engine):
        run_backtest_with(engine)


if __name__ == "__main__":
    unittest.main()
