"""Server-side Firebase Authentication helpers for PocketQuant."""

from __future__ import annotations

import os
from typing import Any


DEFAULT_FIREBASE_PROJECT_ID = "pocket-quant-89f2a"
DEFAULT_FIREBASE_WEB_CONFIG = {
    "apiKey": "AIzaSyDmNdr_svd5sj7gPokNxOp4bvzOsJBc3Is",
    "authDomain": "pocket-quant-89f2a.firebaseapp.com",
    "projectId": DEFAULT_FIREBASE_PROJECT_ID,
    "appId": "1:973286913217:web:31e66d13cf2929d3455040",
    "messagingSenderId": "973286913217",
}


def firebase_project_id() -> str:
    return (
        os.getenv("POCKETQUANT_FIREBASE_PROJECT", DEFAULT_FIREBASE_PROJECT_ID).strip()
        or DEFAULT_FIREBASE_PROJECT_ID
    )


def firebase_web_config() -> dict[str, str]:
    config = dict(DEFAULT_FIREBASE_WEB_CONFIG)
    environment_keys = {
        "apiKey": "POCKETQUANT_FIREBASE_API_KEY",
        "authDomain": "POCKETQUANT_FIREBASE_AUTH_DOMAIN",
        "projectId": "POCKETQUANT_FIREBASE_PROJECT",
        "appId": "POCKETQUANT_FIREBASE_APP_ID",
        "messagingSenderId": "POCKETQUANT_FIREBASE_MESSAGING_SENDER_ID",
    }
    for config_key, environment_key in environment_keys.items():
        value = os.getenv(environment_key)
        if value and value.strip():
            config[config_key] = value.strip()
    return config


def verify_id_token(id_token: str) -> dict[str, Any]:
    """Verify a Firebase ID token and return trusted identity fields."""

    token = str(id_token or "").strip()
    if not token:
        raise ValueError("Firebase did not return an ID token.")

    from google.auth.transport.requests import Request
    from google.oauth2 import id_token as google_id_token

    project_id = firebase_project_id()
    decoded = google_id_token.verify_firebase_token(
        token,
        Request(),
        audience=project_id,
    )
    expected_issuer = f"https://securetoken.google.com/{project_id}"
    if decoded.get("iss") != expected_issuer:
        raise ValueError("The Firebase token issuer is invalid.")
    uid = str(decoded.get("uid") or decoded.get("sub") or "").strip()
    if not uid or len(uid) > 128:
        raise ValueError("The verified Firebase token has no user ID.")
    return {
        "uid": uid,
        "email": str(decoded.get("email") or "").strip(),
        "display_name": str(decoded.get("name") or "").strip(),
        "email_verified": bool(decoded.get("email_verified", False)),
        "provider": _provider_from_token(decoded),
        "expires_at": decoded.get("exp"),
    }


def _provider_from_token(decoded: dict[str, Any]) -> str:
    firebase_claims = decoded.get("firebase")
    if not isinstance(firebase_claims, dict):
        return ""
    sign_in_provider = str(firebase_claims.get("sign_in_provider") or "")
    return {
        "google.com": "Google",
        "password": "Email",
    }.get(sign_in_provider, sign_in_provider)
