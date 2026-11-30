"""Minimal Advanced Trade client with preview-first guarded order submission."""

from __future__ import annotations

import json
import base64
import secrets
import time
import uuid
from typing import Any

import requests


API_HOST = "api.coinbase.com"
API_BASE = f"https://{API_HOST}"


class CoinbaseExecutionError(RuntimeError):
    pass


class CoinbaseAdvancedClient:
    def __init__(self, key_name: str, private_key: str, *, timeout: float = 8.0):
        self.key_name = str(key_name).strip()
        self.private_key = str(private_key).replace("\\n", "\n").strip()
        self.timeout = timeout
        if not self.key_name or not self.private_key:
            raise CoinbaseExecutionError("Coinbase credential is incomplete.")

    @classmethod
    def from_secret_payload(cls, payload: str | bytes) -> "CoinbaseAdvancedClient":
        parsed = json.loads(payload)
        if not isinstance(parsed, dict):
            raise CoinbaseExecutionError("Coinbase secret must be a JSON object.")
        return cls(parsed.get("name", ""), parsed.get("privateKey", ""))

    def _jwt(self, method: str, path: str) -> str:
        import jwt
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        now = int(time.time())
        algorithm = "ES256"
        if "BEGIN" in self.private_key:
            key = serialization.load_pem_private_key(self.private_key.encode(), password=None)
        else:
            decoded = base64.b64decode(self.private_key, validate=True)
            if len(decoded) != 64:
                raise CoinbaseExecutionError("Ed25519 secret must decode to 64 bytes.")
            key = Ed25519PrivateKey.from_private_bytes(decoded[:32])
            algorithm = "EdDSA"
        return jwt.encode(
            {
                "sub": self.key_name,
                "iss": "cdp",
                "aud": ["cdp_service"],
                "nbf": now,
                "exp": now + 120,
                "uri": f"{method.upper()} {API_HOST}{path}",
            },
            key,
            algorithm=algorithm,
            headers={"kid": self.key_name, "nonce": secrets.token_hex(16)},
        )

    def request(self, method: str, path: str, body: dict | None = None) -> dict:
        response = requests.request(
            method.upper(), API_BASE + path,
            headers={
                "Authorization": f"Bearer {self._jwt(method, path)}",
                "Content-Type": "application/json",
                "User-Agent": "PocketQuant-PremiumPlus-Executor/1.0",
            },
            json=body,
            timeout=self.timeout,
        )
        try:
            payload = response.json()
        except ValueError:
            payload = {"message": response.text[:500]}
        if not response.ok:
            raise CoinbaseExecutionError(
                f"Coinbase {method.upper()} {path} failed ({response.status_code}): "
                f"{payload.get('message') or payload.get('error') or 'unknown error'}"
            )
        return payload

    def permissions(self) -> dict:
        return self.request("GET", "/api/v3/brokerage/key_permissions")

    @staticmethod
    def market_configuration(*, side: str, quote_size: float | None = None,
                             base_size: float | None = None) -> dict:
        side = side.upper()
        config: dict[str, str] = {}
        if side == "BUY" and quote_size is not None:
            config["quote_size"] = f"{float(quote_size):.2f}"
        elif side == "SELL" and base_size is not None:
            config["base_size"] = f"{float(base_size):.8f}".rstrip("0").rstrip(".")
        else:
            raise ValueError("BUY requires quote_size and SELL requires base_size.")
        return {"market_market_ioc": config}

    def preview_market_order(self, *, product_id: str, side: str,
                             quote_size: float | None = None,
                             base_size: float | None = None) -> dict:
        body = {
            "product_id": product_id,
            "side": side.upper(),
            "order_configuration": self.market_configuration(
                side=side, quote_size=quote_size, base_size=base_size
            ),
        }
        preview = self.request("POST", "/api/v3/brokerage/orders/preview", body)
        if preview.get("errs"):
            raise CoinbaseExecutionError(f"Coinbase rejected preview: {preview['errs']}")
        return preview

    def create_market_order(self, *, product_id: str, side: str,
                            quote_size: float | None = None,
                            base_size: float | None = None) -> dict:
        preview = self.preview_market_order(
            product_id=product_id, side=side, quote_size=quote_size, base_size=base_size
        )
        body = {
            "client_order_id": str(uuid.uuid4()),
            "product_id": product_id,
            "side": side.upper(),
            "order_configuration": self.market_configuration(
                side=side, quote_size=quote_size, base_size=base_size
            ),
        }
        if preview.get("preview_id"):
            body["preview_id"] = preview["preview_id"]
        result = self.request("POST", "/api/v3/brokerage/orders", body)
        if not result.get("success"):
            raise CoinbaseExecutionError(str(result.get("error_response") or "Order failed."))
        return result

    def get_order(self, order_id: str) -> dict:
        return self.request("GET", f"/api/v3/brokerage/orders/historical/{order_id}")
