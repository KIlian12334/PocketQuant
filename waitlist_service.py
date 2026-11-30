"""Firestore-backed public waitlist for the PocketQuant founding offer."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import re
from typing import Any

import cloud_persistence


WAITLIST_COLLECTION = "pocketquant_waitlist"
OFFER_VERSION = "founding_lifetime_discount_v1"
_EMAIL_PATTERN = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


def normalize_email(value: str) -> str:
    return str(value or "").strip().casefold()


def validate_email(value: str) -> str:
    email = normalize_email(value)
    if len(email) > 254 or not _EMAIL_PATTERN.fullmatch(email):
        raise ValueError("Enter a valid email address.")
    return email


def waitlist_document_id(email: str) -> str:
    normalized = validate_email(email)
    return hashlib.sha256(f"waitlist:{normalized}".encode("utf-8")).hexdigest()[:40]


def join_waitlist(
    email: str,
    *,
    marketing_consent: bool,
    source: str = "landing_page",
    client: Any = None,
) -> dict[str, Any]:
    """Create or refresh a waitlist entry without exposing email in its ID."""

    if not marketing_consent:
        raise ValueError("Confirm that PocketQuant may email you about beta access.")

    normalized = validate_email(email)
    client = client or cloud_persistence._firestore_client()
    reference = client.collection(WAITLIST_COLLECTION).document(
        waitlist_document_id(normalized)
    )
    snapshot = reference.get()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    existing = snapshot.to_dict() or {} if snapshot.exists else {}
    created_at = str(existing.get("created_at", "")).strip() or now
    payload = {
        "email": normalized,
        "created_at": created_at,
        "updated_at": now,
        "source": str(source or "landing_page").strip()[:80],
        "status": "waiting",
        "release_reminder_requested": True,
        "marketing_consent": True,
        "founding_lifetime_discount_eligible": True,
        "offer_version": OFFER_VERSION,
    }
    reference.set(payload, merge=True)
    return {"email": normalized, "already_joined": bool(existing), **payload}
