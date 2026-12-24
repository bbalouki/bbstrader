import pytest

from bbstrader.compat import (
    MT5_CONSTANTS,
    MT5_FUNCTIONS,
    build_metatrader5_stub,
)


@pytest.mark.parametrize("name", MT5_FUNCTIONS)
def test_stub_functions_refuse_to_run(name):
    stub = build_metatrader5_stub()

    with pytest.raises(RuntimeError, match=name):
        getattr(stub, name)()


def test_stub_rejects_unknown_names():
    assert not hasattr(build_metatrader5_stub(), "not_a_metatrader_name")


def test_constants_match_the_real_package():
    mt5 = pytest.importorskip("MetaTrader5")
    if not hasattr(mt5, "__version__"):
        pytest.skip("The real MetaTrader5 package is not installed.")

    real = {name: getattr(mt5, name, None) for name in MT5_CONSTANTS}

    assert real == dict(MT5_CONSTANTS)
