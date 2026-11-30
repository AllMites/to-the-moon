import pytest

from ttm.engine.fees import FeeModel, load_fees

# Hand-computed against the placeholder values in config/fees.toml:
# commission 0.25% (min PHP 20), VAT 12% on commission, PSE 0.005%, SCCP 0.01%,
# sales tax 0.1% on sells. If the config changes, recompute these by hand.
PLACEHOLDER = FeeModel(0.0025, 20.0, 0.12, 0.00005, 0.0001, 0.001, 5000.0)


def test_config_loads_placeholder_values():
    assert load_fees() == PLACEHOLDER


def test_buy_100k_by_hand():
    b = PLACEHOLDER.breakdown(100_000.0, "buy")
    # commission 250, VAT 30, PSE 5, SCCP 10, no sales tax on a buy
    assert b == pytest.approx(
        {"commission": 250.0, "vat": 30.0, "pse_fee": 5.0, "sccp_fee": 10.0, "sales_tax": 0.0})
    assert PLACEHOLDER.total(100_000.0, "buy") == pytest.approx(295.0)


def test_sell_100k_adds_sales_tax():
    # 295 + sales tax 100
    assert PLACEHOLDER.total(100_000.0, "sell") == pytest.approx(395.0)


def test_minimum_commission_small_trade():
    # 0.25% of 1,000 = 2.50 < 20 -> 20; VAT 2.40; PSE 0.05; SCCP 0.10
    assert PLACEHOLDER.total(1_000.0, "buy") == pytest.approx(22.55)
    # sell adds sales tax 1.00
    assert PLACEHOLDER.total(1_000.0, "sell") == pytest.approx(23.55)


def test_max_buy_gross_spends_exactly_cash():
    for cash in (100.0, 1_000.0, 5_000.0, 100_000.0, 1e7):
        g = PLACEHOLDER.max_buy_gross(cash)
        assert g + PLACEHOLDER.total(g, "buy") == pytest.approx(cash)
    # cash below the fee floor buys nothing
    assert PLACEHOLDER.max_buy_gross(20.0) == 0.0


def test_negative_rate_rejected_and_bad_side():
    with pytest.raises(ValueError):
        FeeModel(-0.1, 0, 0, 0, 0, 0)
    with pytest.raises(ValueError):
        PLACEHOLDER.total(100.0, "short")
