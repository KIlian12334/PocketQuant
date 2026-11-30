from __future__ import annotations

import json
import os

from google.cloud import secretmanager
import requests

from .config import SETTINGS


def run() -> dict[str, str | bool]:
    """Validate the configured Instagram token and persist its account ID."""
    token = os.environ.get("INSTAGRAM_ACCESS_TOKEN", "").strip()
    if not token:
        raise RuntimeError("INSTAGRAM_ACCESS_TOKEN is not configured.")

    response = requests.get(
        f"https://graph.instagram.com/{SETTINGS.graph_api_version}/me",
        headers={"Authorization": f"Bearer {token}"},
        params={"fields": "id,user_id,username,account_type"},
        timeout=30,
    )
    response.raise_for_status()
    profile = response.json()
    account_id = str(profile.get("user_id") or profile.get("id") or "").strip()
    if not account_id:
        raise RuntimeError("Instagram profile response omitted the account ID.")

    client = secretmanager.SecretManagerServiceClient()
    parent = (
        f"projects/{SETTINGS.project_id}/secrets/content-instagram-account-id"
    )
    client.add_secret_version(
        parent=parent,
        payload={"data": account_id.encode("utf-8")},
    )
    return {
        "token_valid": True,
        "username": str(profile.get("username") or ""),
        "account_type": str(profile.get("account_type") or ""),
        "account_id": account_id,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
