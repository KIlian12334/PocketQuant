from unittest.mock import Mock, patch

import pytest

import execution_control


def test_private_account_requires_exact_email_and_tier():
    execution_control.assert_private_account(
        "uid", "KILIAN_KLIMENTA@WEB.DE", "premium_plus"
    )
    with pytest.raises(PermissionError):
        execution_control.assert_private_account("uid", "other@example.com", "premium_plus")
    with pytest.raises(PermissionError):
        execution_control.assert_private_account("uid", execution_control.AUTHORIZED_EMAIL, "beta")


def test_create_deployment_enforces_initial_market_and_size_limits():
    with patch.object(execution_control, "_profile_ref") as profile_ref:
        document = Mock()
        profile_ref.return_value.collection.return_value.document.return_value = document
        deployment_id = execution_control.create_deployment(
            uid="uid", email=execution_control.AUTHORIZED_EMAIL,
            access_tier="premium_plus", strategy_payload={"strategy_id": "s1"},
            source_label="s1", product_id="BTC-USD", interval="1m",
            mode="paper", quote_size=10,
        )
        assert deployment_id
        stored = document.set.call_args.args[0]
        assert stored["live_armed"] is False
        assert stored["limits"]["max_quote_per_order"] == 10.0

    with pytest.raises(ValueError):
        execution_control.create_deployment(
            uid="uid", email=execution_control.AUTHORIZED_EMAIL,
            access_tier="premium_plus", strategy_payload={}, source_label="s",
            product_id="ETH-USD", interval="1m", mode="live", quote_size=10,
        )


def test_paper_portfolio_supports_eth_and_persists_allocation_identity():
    with patch.object(execution_control, "_profile_ref") as profile_ref:
        document = Mock()
        profile_ref.return_value.collection.return_value.document.return_value = document
        first = execution_control.create_deployment(
            uid="uid", email=execution_control.AUTHORIZED_EMAIL,
            access_tier="premium_plus", strategy_payload={"strategy_id": "eth"},
            source_label="eth", product_id="ETH-USD", interval="4h",
            mode="paper", quote_size=3.5, portfolio_id="portfolio-1",
            allocation_pct=35.0, deployment_key="stable-key",
        )
        second = execution_control.create_deployment(
            uid="uid", email=execution_control.AUTHORIZED_EMAIL,
            access_tier="premium_plus", strategy_payload={"strategy_id": "eth"},
            source_label="eth", product_id="ETH-USD", interval="4h",
            mode="paper", quote_size=3.5, portfolio_id="portfolio-1",
            allocation_pct=35.0, deployment_key="stable-key",
        )

    assert first == second
    stored = document.set.call_args.args[0]
    assert stored["portfolio_id"] == "portfolio-1"
    assert stored["allocation_pct"] == 35.0
    assert stored["product_id"] == "ETH-USD"
