import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from bbstrader.metatrader import copier as copier_module
from bbstrader.metatrader.copier import (
    Mt5,
    OrderAction,
    TradeCopier,
    calculate_copy_lot,
    get_lots_from_string,
    get_symbols_from_string,
)

SOURCE_ID = 99
SYMBOL = "EURUSD"
BUY, SELL, BUY_LIMIT, BUY_STOP_LIMIT = 0, 1, 2, 6


def magic(ticket):
    return int(f"{SOURCE_ID}{ticket}")


def make_trade(ticket, type=BUY, **fields):
    defaults = {
        "symbol": SYMBOL,
        "magic": 0,
        "volume": 0.5,
        "sl": 1.0,
        "tp": 1.2,
        "price_open": 1.1,
        "price_current": 1.1,
        "price_stoplimit": 0.0,
        "comment": "",
    }
    return SimpleNamespace(ticket=ticket, type=type, **(defaults | fields))


@pytest.fixture
def destination():
    return {"login": 2, "path": "dest", "symbols": [SYMBOL], "mode": "replicate"}


@pytest.fixture
def account():
    """Patch `Account` with a broker accepting lots from 0.01 to 10."""
    with patch.object(copier_module, "Account") as account_class:
        account = account_class.return_value
        account.get_symbol_info.return_value = SimpleNamespace(
            volume_step=0.01, volume_min=0.01, volume_max=10.0
        )
        yield account


@pytest.fixture
def order_send(account):
    with (
        patch.object(copier_module, "check_mt5_connection"),
        patch.multiple(
            Mt5,
            last_error=MagicMock(return_value=(-1, "Terminal error")),
            symbol_select=MagicMock(return_value=True),
            symbol_info=MagicMock(return_value=SimpleNamespace(spread=3)),
            symbol_info_tick=MagicMock(return_value=SimpleNamespace(bid=1.1, ask=1.2)),
            order_send=MagicMock(
                return_value=SimpleNamespace(retcode=Mt5.TRADE_RETCODE_DONE)
            ),
        ),
    ):
        yield Mt5.order_send


@pytest.fixture
def make_copier(destination):
    def build(**source):
        source = {"login": 1, "path": "source", "id": SOURCE_ID} | source
        return TradeCopier(source, [destination], shutdown_event=threading.Event())

    return build


@pytest.fixture
def copier(make_copier):
    return make_copier()


@pytest.mark.parametrize(
    ("mode", "value", "expected"),
    [
        ("replicate", None, 0.5),
        ("fix", 0.2, 0.2),
        ("multiply", 3, 1.5),
        ("percentage", 50, 0.25),
        ("dynamic", None, 1.0),
        ("specific", {SYMBOL: 0.7}, 0.7),
        ("fix", 0.001, 0.01),
        ("fix", 50, 5.0),
    ],
)
def test_copy_lot_follows_mode_and_broker_limits(
    account, destination, mode, value, expected
):
    lot = calculate_copy_lot(
        0.5,
        SYMBOL,
        destination,
        mode=mode,
        value=value,
        source_eqty=1000,
        dest_eqty=2000,
    )

    assert lot == pytest.approx(expected)


@pytest.mark.parametrize("mode", ["fix", "multiply", "percentage"])
def test_copy_lot_rejects_zero(account, destination, mode):
    with pytest.raises(ValueError):
        calculate_copy_lot(0.5, SYMBOL, destination, mode=mode, value=0)


def test_copy_lot_rejects_empty_source_account(account, destination):
    with pytest.raises(ValueError, match="equity is zero"):
        calculate_copy_lot(
            0.5, SYMBOL, destination, mode="dynamic", source_eqty=0, dest_eqty=100
        )


def test_symbols_and_lots_are_parsed_from_text():
    assert get_symbols_from_string("EURUSD, GBPUSD") == ["EURUSD", "GBPUSD"]
    assert get_symbols_from_string("A.s:A_i,\nB.s:B_i,") == {"A.s": "A_i", "B.s": "B_i"}
    assert get_lots_from_string("A:0.1, B:2") == {"A": 0.1, "B": 2.0}


@pytest.mark.parametrize("text", ["", "EURUSD", "A:B"])
def test_malformed_symbols_are_rejected(text):
    with pytest.raises(ValueError):
        get_symbols_from_string(text)


def test_shared_source_requires_an_id(make_copier):
    with pytest.raises(ValueError, match="valide ID"):
        make_copier(id=0, unique=False)


def test_only_uncopied_positions_are_new(copier, destination):
    copied, fresh = make_trade(1), make_trade(2)
    existing = [make_trade(50, magic=magic(1))]

    actions = copier._get_new_positions([copied, fresh], existing, destination)

    assert actions == [(OrderAction.COPY_NEW, fresh, destination)]


@pytest.mark.parametrize(
    ("type", "price", "copied"),
    [(BUY, 1.2, False), (BUY, 1.1, True), (SELL, 1.0, False), (SELL, 1.1, True)],
)
def test_position_that_moved_past_slippage_is_not_copied(
    copier, destination, type, price, copied
):
    position = make_trade(1, type, price_current=price, profit=1.0)

    actions = copier._get_new_positions([position], [], destination)

    assert bool(actions) is copied


def test_changed_stops_are_propagated(copier, destination):
    source = make_trade(1, sl=1.05)
    same = make_trade(2)
    existing = [make_trade(50, magic=magic(1)), make_trade(51, magic=magic(2))]

    actions = copier._get_modified_positions([source, same], existing, destination)

    assert actions == [(OrderAction.MODIFY, 50, SYMBOL, source, destination)]


def test_shared_source_leaves_trades_from_elsewhere_alone(make_copier, destination):
    orphan = make_trade(50, magic=magic(1))
    manual = make_trade(51, magic=0)

    actions = make_copier(unique=False)._get_closed_positions(
        [], [orphan, manual], destination
    )

    assert actions == [(OrderAction.CLOSE, SYMBOL, orphan, destination)]


def test_default_source_also_closes_manual_trades(copier, destination):
    manual = make_trade(51, magic=0)

    actions = copier._get_closed_positions([], [manual], destination)

    assert actions == [(OrderAction.CLOSE, SYMBOL, manual, destination)]


def test_triggered_order_is_replaced_by_its_position(copier, destination):
    position = make_trade(1)
    pending = make_trade(60, BUY_LIMIT, magic=magic(1))

    actions = copier._get_positions_to_sync([position], [pending], destination)

    assert [action[0] for action in actions] == [
        OrderAction.SYNC_REMOVE,
        OrderAction.SYNC_ADD,
    ]


@pytest.mark.parametrize(
    ("type", "action", "price"),
    [
        (BUY, Mt5.TRADE_ACTION_DEAL, 1.2),
        (SELL, Mt5.TRADE_ACTION_DEAL, 1.1),
        (BUY_LIMIT, Mt5.TRADE_ACTION_PENDING, 1.05),
    ],
)
def test_copied_trade_keeps_direction_size_and_stops(
    copier, destination, order_send, type, action, price
):
    copier.copy_new_trade(make_trade(1, type, price_open=1.05), destination)

    request = order_send.call_args.args[0]
    assert request["action"] == action
    assert request["type"] == type
    assert request["price"] == price
    assert request["volume"] == 0.5
    assert (request["sl"], request["tp"]) == (1.0, 1.2)
    assert request["magic"] == magic(1)


def test_copied_stop_limit_order_keeps_its_prices(copier, destination, order_send):
    order = make_trade(1, BUY_STOP_LIMIT, price_open=1.3, price_stoplimit=1.25)

    copier.copy_new_order(order, destination)

    request = order_send.call_args.args[0]
    assert (request["price"], request["stoplimit"]) == (1.3, 1.25)


@pytest.mark.parametrize(
    ("type", "closing_type"),
    [(BUY, Mt5.ORDER_TYPE_SELL), (SELL, Mt5.ORDER_TYPE_BUY)],
)
def test_closing_a_position_sends_the_opposite_order(
    copier, destination, order_send, type, closing_type
):
    copier.remove_position(SYMBOL, make_trade(50, type), destination)

    request = order_send.call_args.args[0]
    assert request["type"] == closing_type
    assert request["position"] == 50
    assert request["volume"] == 0.5


def test_unsupported_filling_mode_falls_back(copier, destination, order_send):
    order_send.side_effect = [
        SimpleNamespace(retcode=Mt5.TRADE_RETCODE_INVALID_FILL),
        SimpleNamespace(retcode=Mt5.TRADE_RETCODE_DONE),
    ]

    copier.copy_new_position(make_trade(1), destination)

    assert order_send.call_count == 2


def test_lack_of_money_stops_the_copier(copier, destination, order_send):
    order_send.return_value = SimpleNamespace(retcode=Mt5.TRADE_RETCODE_NO_MONEY)

    copier.copy_new_position(make_trade(1), destination)

    assert not copier.running
    assert copier.shutdown_event.is_set()


def test_copied_request_respects_metatrader_argument_rules(
    copier, destination, account, order_send
):
    account.get_symbol_info.return_value.volume_step = 1.0
    trade = make_trade(1, volume=2.0, comment="a comment close to the limit")

    copier.copy_new_position(trade, destination)

    request = order_send.call_args.args[0]
    assert isinstance(request["volume"], float)
    assert len(request["comment"]) <= 29


def test_timed_out_copy_is_not_sent_again(copier, destination, order_send):
    order_send.return_value = SimpleNamespace(retcode=Mt5.TRADE_RETCODE_TIMEOUT)

    copier.copy_new_position(make_trade(1), destination)
    copier.copy_new_position(make_trade(1), destination)

    assert order_send.call_count == 1


def test_unconfirmed_copy_is_sent_again_after_a_while(copier, destination, order_send):
    with patch.object(copier_module.time, "monotonic") as clock:
        clock.return_value = 100.0
        copier.copy_new_position(make_trade(1), destination)
        clock.return_value = 111.0
        copier.copy_new_position(make_trade(1), destination)

    assert order_send.call_count == 2


def test_failed_action_does_not_log_the_password(copier, destination, order_send):
    order_send.return_value = None
    destination["password"] = "top-secret"
    messages = []

    with patch.object(
        TradeCopier, "log_message", lambda self, m, type: messages.append(m)
    ):
        copier._execute_position_action(
            (OrderAction.CLOSE, SYMBOL, make_trade(50), destination)
        )

    assert messages
    assert "top-secret" not in "".join(messages)


class FakeTerminals:
    """
    Several accounts behind the single connection that a process can hold.

    `connect` selects the account, and every call then applies to that account.
    """

    def __init__(self, *logins):
        self.positions = {login: [] for login in logins}
        self.orders = {login: [] for login in logins}
        self.unreadable = set()
        self.active = None
        self.sent = []
        self.next_ticket = 1000

    def connect(self, login=None, **kwargs):
        self.active = login
        return True

    def positions_get(self):
        if (self.active, "positions") in self.unreadable:
            return None
        return list(self.positions[self.active])

    def orders_get(self):
        if (self.active, "orders") in self.unreadable:
            return None
        return list(self.orders[self.active])

    def order_send(self, request):
        self.sent.append((self.active, dict(request)))
        positions, orders = self.positions[self.active], self.orders[self.active]
        if request["action"] == Mt5.TRADE_ACTION_REMOVE:
            orders[:] = [o for o in orders if o.ticket != request["order"]]
        elif request["action"] == Mt5.TRADE_ACTION_SLTP:
            for position in positions:
                if position.ticket == request["position"]:
                    position.sl, position.tp = request["sl"], request["tp"]
        elif "position" in request:
            positions[:] = [p for p in positions if p.ticket != request["position"]]
        else:
            self.next_ticket += 1
            is_deal = request["action"] == Mt5.TRADE_ACTION_DEAL
            (positions if is_deal else orders).append(
                make_trade(
                    self.next_ticket,
                    request["type"],
                    symbol=request["symbol"],
                    magic=request["magic"],
                    volume=request["volume"],
                    sl=request["sl"],
                    tp=request["tp"],
                    price_open=request["price"],
                )
            )
        return SimpleNamespace(retcode=Mt5.TRADE_RETCODE_DONE)


@pytest.fixture
def terminals(account, order_send):
    terminals = FakeTerminals(1, 2, 3)

    def open_account(**kwargs):
        terminals.connect(**kwargs)
        return account

    copier_module.Account.side_effect = open_account
    copier_module.check_mt5_connection.side_effect = terminals.connect
    order_send.side_effect = terminals.order_send
    with patch.object(copier_module, "client", terminals):
        yield terminals


def sync(copier, destination, cycles=1):
    for _ in range(cycles):
        copier.copy_positions(destination)
        copier.copy_orders(destination)


def test_trades_are_mirrored_through_their_whole_life(copier, destination, terminals):
    source = make_trade(1)
    terminals.positions[1] = [source]
    terminals.orders[1] = [make_trade(2, BUY_LIMIT)]

    sync(copier, destination, cycles=3)
    assert [p.magic for p in terminals.positions[2]] == [magic(1)]
    assert [o.magic for o in terminals.orders[2]] == [magic(2)]

    source.sl = 1.05
    sync(copier, destination)
    assert terminals.positions[2][0].sl == 1.05

    terminals.positions[1] = []
    terminals.orders[1] = []
    sync(copier, destination)
    assert terminals.positions[2] == []
    assert terminals.orders[2] == []


def test_triggered_order_becomes_exactly_one_position(copier, destination, terminals):
    terminals.orders[1] = [make_trade(1, BUY_LIMIT)]
    sync(copier, destination)

    terminals.orders[1] = []
    terminals.positions[1] = [make_trade(1)]
    sync(copier, destination, cycles=3)

    assert [p.magic for p in terminals.positions[2]] == [magic(1)]
    assert terminals.orders[2] == []


@pytest.mark.parametrize("kind", ["positions", "orders"])
@pytest.mark.parametrize("login", [1, 2])
def test_unreadable_account_never_triggers_trades(
    copier, destination, terminals, login, kind
):
    terminals.positions[1] = [make_trade(1)]
    terminals.orders[1] = [make_trade(2, BUY_LIMIT)]
    sync(copier, destination)
    terminals.sent.clear()
    copier._sent_copies.clear()
    terminals.unreadable.add((login, kind))

    with pytest.raises(ConnectionError, match=f"@{login}"):
        copier.copy_positions(destination)
    with pytest.raises(ConnectionError, match=f"@{login}"):
        copier.copy_orders(destination)

    assert terminals.sent == []


def test_run_copies_to_each_destination_account(destination, terminals):
    terminals.positions[1] = [make_trade(1)]
    other = destination | {"login": 3, "path": "other"}
    copier = TradeCopier(
        {"login": 1, "path": "source", "id": SOURCE_ID},
        [destination, other],
        shutdown_event=threading.Event(),
    )
    cycles = iter([None, None, copier.shutdown_event.set])

    def next_cycle(_):
        stop = next(cycles)
        if stop is not None:
            stop()

    with patch.object(copier_module.time, "sleep", next_cycle):
        copier.run()

    assert [login for login, _ in terminals.sent] == [2, 3]
    assert not copier.running


def test_run_survives_a_failing_cycle(copier, destination, terminals):
    terminals.positions[1] = [make_trade(1)]
    terminals.unreadable.add((1, "positions"))
    cycles = iter([terminals.unreadable.clear, copier.shutdown_event.set])

    with patch.object(copier_module.time, "sleep", lambda _: next(cycles)()):
        copier.run()

    assert len(terminals.positions[2]) == 1


def test_destination_sharing_the_source_terminal_is_skipped(terminals, destination):
    destination["path"] = "source"
    copier = TradeCopier(
        {"login": 1, "path": "source", "id": SOURCE_ID},
        [destination],
        shutdown_event=threading.Event(),
    )

    copier.run()
    copier.start_copy_process(destination)

    assert terminals.sent == []
