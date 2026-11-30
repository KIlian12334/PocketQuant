import json
import base64
from unittest.mock import Mock, patch

import pytest

from coinbase_execution import CoinbaseAdvancedClient, CoinbaseExecutionError


KEY = "organizations/example/apiKeys/example"
PRIVATE = "-----BEGIN EC PRIVATE KEY-----\nignored\n-----END EC PRIVATE KEY-----"


def client():
    return CoinbaseAdvancedClient(KEY, PRIVATE)


def test_secret_payload_preserves_multiline_key():
    value = CoinbaseAdvancedClient.from_secret_payload(json.dumps({
        "name": KEY, "privateKey": PRIVATE.replace("\n", "\\n")
    }))
    assert value.key_name == KEY
    assert "\n" in value.private_key


def test_buy_configuration_uses_quote_size_only():
    assert client().market_configuration(side="BUY", quote_size=10) == {
        "market_market_ioc": {"quote_size": "10.00"}
    }


def test_sell_configuration_uses_base_size_only():
    assert client().market_configuration(side="SELL", base_size=0.0012) == {
        "market_market_ioc": {"base_size": "0.0012"}
    }


def test_create_order_requires_clean_preview_and_reuses_preview_id():
    api = client()
    api.request = Mock(side_effect=[
        {"preview_id": "preview-1", "errs": []},
        {"success": True, "success_response": {"order_id": "order-1"}},
    ])
    result = api.create_market_order(product_id="BTC-USD", side="BUY", quote_size=10)
    assert result["success_response"]["order_id"] == "order-1"
    create_body = api.request.call_args_list[1].args[2]
    assert create_body["preview_id"] == "preview-1"
    assert create_body["client_order_id"]


def test_preview_error_prevents_create_order():
    api = client()
    api.request = Mock(return_value={"errs": ["PREVIEW_INSUFFICIENT_FUND"]})
    with pytest.raises(CoinbaseExecutionError):
        api.create_market_order(product_id="BTC-USD", side="BUY", quote_size=10)
    assert api.request.call_count == 1


def test_ed25519_secret_builds_eddsa_jwt():
    api = CoinbaseAdvancedClient(KEY, base64.b64encode(bytes(range(64))).decode())
    token = api._jwt("GET", "/api/v3/brokerage/key_permissions")
    import jwt
    assert jwt.get_unverified_header(token)["alg"] == "EdDSA"
