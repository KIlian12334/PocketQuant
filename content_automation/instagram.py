from __future__ import annotations

import hashlib
import hmac
import time
from typing import Any

import requests


class InstagramPublisher:
    """Official Instagram API carousel publisher with idempotency handled above."""

    def __init__(
        self,
        *,
        account_id: str,
        access_token: str,
        api_version: str,
        app_secret: str | None = None,
    ) -> None:
        self.account_id = account_id
        self.access_token = access_token
        self.base = f"https://graph.instagram.com/{api_version}"
        self.app_secret_proof = (
            hmac.new(
                app_secret.encode("utf-8"),
                access_token.encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()
            if app_secret
            else None
        )

    def _auth(self) -> dict[str, str]:
        auth = {"access_token": self.access_token}
        if self.app_secret_proof:
            auth["appsecret_proof"] = self.app_secret_proof
        return auth

    def _post(self, path: str, data: dict[str, Any]) -> dict[str, Any]:
        response = requests.post(
            f"{self.base}/{path.lstrip('/')}",
            data={**data, **self._auth()},
            timeout=45,
        )
        response.raise_for_status()
        value = response.json()
        if "id" not in value:
            raise RuntimeError(f"Instagram response omitted id: {value}")
        return value

    def publish_carousel(self, *, image_urls: list[str], caption: str) -> str:
        if len(image_urls) != 4:
            raise ValueError("PocketQuant posts exactly four carousel slides.")
        child_ids = []
        for url in image_urls:
            child = self._post(
                f"{self.account_id}/media",
                {"image_url": url, "is_carousel_item": "true"},
            )
            child_ids.append(str(child["id"]))
        parent = self._post(
            f"{self.account_id}/media",
            {
                "media_type": "CAROUSEL",
                "children": ",".join(child_ids),
                "caption": caption,
            },
        )
        self._wait_until_ready(str(parent["id"]))
        published = self._post(
            f"{self.account_id}/media_publish",
            {"creation_id": str(parent["id"])},
        )
        return str(published["id"])

    def refresh_long_lived_token(self) -> str:
        """Refresh an Instagram long-lived user token before its expiry."""
        response = requests.get(
            "https://graph.instagram.com/refresh_access_token",
            params={
                "grant_type": "ig_refresh_token",
                "access_token": self.access_token,
            },
            timeout=30,
        )
        response.raise_for_status()
        token = str(response.json().get("access_token", "")).strip()
        if not token:
            raise RuntimeError("Instagram token refresh omitted access_token.")
        return token

    def _wait_until_ready(self, container_id: str) -> None:
        for _ in range(12):
            response = requests.get(
                f"{self.base}/{container_id}",
                params={"fields": "status_code", **self._auth()},
                timeout=30,
            )
            response.raise_for_status()
            status = str(response.json().get("status_code", "")).upper()
            if status == "FINISHED":
                return
            if status in {"ERROR", "EXPIRED"}:
                raise RuntimeError(f"Instagram container status is {status}.")
            time.sleep(5)
        raise TimeoutError("Instagram carousel container did not become ready.")
