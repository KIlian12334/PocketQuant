"""Persistent, account-bound control plane for Premium+ execution."""

from __future__ import annotations

from datetime import datetime, timezone
import os
import hashlib
import uuid
from typing import Any

import cloud_persistence
from google.cloud import firestore


AUTHORIZED_EMAIL = os.getenv(
    "POCKETQUANT_EXECUTION_EMAIL", "kilian_klimenta@web.de"
).strip().casefold()
DEPLOYMENT_COLLECTION = "execution_deployments"
INTEGRATION_DOCUMENT = "coinbase"
DEFAULT_LIMITS = {
    "max_quote_per_order": 10.0,
    "max_gross_exposure": 25.0,
    "max_orders_per_day": 3,
    "max_daily_loss": 5.0,
}
PAPER_PRODUCTS = {"BTC-USD", "ETH-USD"}
LIVE_PRODUCTS = {"BTC-USD"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _profile_ref(uid: str, client=None):
    client = client or cloud_persistence._firestore_client()
    profile_id = cloud_persistence.profile_document_id_from_uid(uid)
    return client.collection(cloud_persistence.PROFILE_COLLECTION).document(profile_id)


def assert_private_account(uid: str, email: str, access_tier: str) -> None:
    if not str(uid or "").strip():
        raise PermissionError("A verified account is required.")
    if str(email or "").strip().casefold() != AUTHORIZED_EMAIL:
        raise PermissionError("Execution is bound to the authorized Premium+ account.")
    if str(access_tier or "").strip() != "premium_plus":
        raise PermissionError("Execution is available only in Premium+.")


def create_deployment(
    *, uid: str, email: str, access_tier: str, strategy_payload: dict,
    source_label: str, product_id: str, interval: str, mode: str,
    quote_size: float = 10.0, portfolio_id: str = "",
    allocation_pct: float | None = None, deployment_key: str = "",
) -> str:
    assert_private_account(uid, email, access_tier)
    normalized_mode = str(mode).strip().lower()
    if normalized_mode not in {"paper", "live"}:
        raise ValueError("Mode must be paper or live.")
    product = str(product_id).strip().upper()
    supported = PAPER_PRODUCTS if normalized_mode == "paper" else LIVE_PRODUCTS
    if product not in supported:
        label = "paper" if normalized_mode == "paper" else "live"
        raise ValueError(f"The guarded {label} release does not support {product}.")
    quote = float(quote_size)
    if quote <= 0 or quote > DEFAULT_LIMITS["max_quote_per_order"]:
        raise ValueError("Order size must be between $0 and $10.")
    allocation = float(allocation_pct) if allocation_pct is not None else None
    if allocation is not None and not 0 < allocation <= 100:
        raise ValueError("Portfolio allocation must be greater than 0 and at most 100%.")
    stable_key = str(deployment_key or "").strip()
    deployment_id = (
        hashlib.sha256(stable_key.encode("utf-8")).hexdigest()[:32]
        if stable_key else uuid.uuid4().hex
    )
    document = {
        "deployment_id": deployment_id,
        "owner_email": AUTHORIZED_EMAIL,
        "strategy_payload": cloud_persistence._firestore_encode(strategy_payload),
        "strategy_id": str(strategy_payload.get("strategy_id") or source_label or "Strategy"),
        "source_label": str(source_label or "Strategy"),
        "portfolio_id": str(portfolio_id or ""),
        "allocation_pct": allocation,
        "product_id": product,
        "interval": str(interval).strip(),
        "mode": normalized_mode,
        "quote_size": quote,
        "active": True,
        "live_armed": False,
        "kill_switch": False,
        "limits": dict(DEFAULT_LIMITS),
        "status": "queued",
        "created_at": _now(),
        "updated_at": _now(),
    }
    _profile_ref(uid).collection(DEPLOYMENT_COLLECTION).document(deployment_id).set(document)
    return deployment_id


def list_deployments(uid: str) -> list[dict[str, Any]]:
    if not str(uid or "").strip():
        return []
    rows = []
    for snapshot in _profile_ref(uid).collection(DEPLOYMENT_COLLECTION).stream():
        row = snapshot.to_dict() or {}
        row["strategy_payload"] = cloud_persistence._firestore_decode(
            row.get("strategy_payload", {})
        )
        rows.append(row)
    return sorted(rows, key=lambda item: str(item.get("created_at", "")), reverse=True)


def list_execution_portfolios(uid: str) -> list[dict[str, Any]]:
    if not str(uid or "").strip():
        return []
    rows = []
    for snapshot in _profile_ref(uid).collection("execution_portfolios").stream():
        row = snapshot.to_dict() or {}
        row["portfolio_id"] = str(row.get("portfolio_id") or snapshot.id)
        rows.append(row)
    return sorted(rows, key=lambda item: str(item.get("updated_at", "")), reverse=True)


def execution_portfolio_samples(
    uid: str,
    portfolio_id: str,
    *,
    limit: int = 240,
) -> list[dict[str, Any]]:
    if not str(uid or "").strip() or not str(portfolio_id or "").strip():
        return []
    query = (
        _profile_ref(uid)
        .collection("execution_portfolios")
        .document(str(portfolio_id))
        .collection("samples")
        .order_by("timestamp", direction=firestore.Query.DESCENDING)
        .limit(max(1, min(1000, int(limit))))
    )
    rows = [snapshot.to_dict() or {} for snapshot in query.stream()]
    return sorted(rows, key=lambda item: str(item.get("timestamp", "")))


def update_deployment(uid: str, deployment_id: str, **updates: Any) -> None:
    allowed = {"active", "kill_switch", "live_armed"}
    clean = {key: value for key, value in updates.items() if key in allowed}
    if not clean:
        return
    clean["updated_at"] = _now()
    _profile_ref(uid).collection(DEPLOYMENT_COLLECTION).document(deployment_id).set(clean, merge=True)


def integration_state(uid: str) -> dict[str, Any]:
    snapshot = _profile_ref(uid).collection("integrations").document(INTEGRATION_DOCUMENT).get()
    return snapshot.to_dict() or {} if snapshot.exists else {}


def set_execution_enabled(*, uid: str, email: str, access_tier: str, enabled: bool) -> None:
    assert_private_account(uid, email, access_tier)
    _profile_ref(uid).collection("integrations").document(INTEGRATION_DOCUMENT).set(
        {"execution_enabled": bool(enabled), "execution_enabled_at": _now()}, merge=True
    )
