"""Stripe subscription and entitlement helpers for PocketQuant."""

from __future__ import annotations

from datetime import datetime, timezone
import os
import re
import secrets
import string
from typing import Any
from urllib.parse import urlencode

import cloud_persistence


STRIPE_API_VERSION = "2026-06-24.dahlia"
BILLING_DOCUMENT = "subscription"
INTERNAL_ACCESS_DOCUMENT = "access"
FREE_USAGE_DOCUMENT = "free_nl_prompts"
WEBHOOK_EVENT_COLLECTION = "pocketquant_stripe_webhook_events"
PAID_ACCESS_STATUS = "active"
ACCESS_NONE = "none"
ACCESS_FREE = "free"
ACCESS_BETA = "beta"
ACCESS_SUBSCRIBER = "subscriber"
ACCESS_PREMIUM_PLUS = "premium_plus"
FREE_NL_PROMPT_LIMIT = 5
EXPECTED_CURRENCY = "eur"
EXPECTED_UNIT_AMOUNT = 699
EXPECTED_INTERVAL = "month"
NON_LIVE_WORKSPACES = (
    "Natural Language",
    "LiteScript",
    "Research",
    "Education",
    "LiteScript Academy",
)


class BillingConfigurationError(RuntimeError):
    """Raised when the Stripe billing configuration is incomplete or unsafe."""


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def billing_namespace() -> str:
    """Return a Firestore-safe billing namespace for isolated environments."""

    raw = str(os.getenv("POCKETQUANT_BILLING_NAMESPACE", "")).strip().lower()
    return re.sub(r"[^a-z0-9_-]+", "_", raw).strip("_")


def billing_document_name() -> str:
    namespace = billing_namespace()
    return BILLING_DOCUMENT if not namespace else f"{BILLING_DOCUMENT}_{namespace}"


def webhook_event_collection_name() -> str:
    namespace = billing_namespace()
    if not namespace:
        return WEBHOOK_EVENT_COLLECTION
    return f"{WEBHOOK_EVENT_COLLECTION}_{namespace}"


def stripe_test_mode_required() -> bool:
    return _env_bool("STRIPE_REQUIRE_TEST_MODE")


def _configured_mode_is_valid(*, livemode: bool) -> bool:
    if _env_bool("STRIPE_REQUIRE_LIVE_MODE") and not livemode:
        return False
    if stripe_test_mode_required() and livemode:
        return False
    return True


def stripe_secret_key() -> str:
    return str(os.getenv("STRIPE_SECRET_KEY", "")).strip()


def stripe_price_id() -> str:
    return str(os.getenv("STRIPE_PRICE_ID", "")).strip()


def stripe_webhook_secret() -> str:
    return str(os.getenv("STRIPE_WEBHOOK_SECRET", "")).strip()


def public_app_url() -> str:
    return str(
        os.getenv(
            "POCKETQUANT_PUBLIC_URL",
            "https://betatest-rlgvv5jadq-ew.a.run.app",
        )
    ).strip().rstrip("/")


def stripe_key_is_live() -> bool:
    return stripe_secret_key().startswith(("sk_live_", "rk_live_"))


def checkout_available() -> bool:
    configured = bool(stripe_secret_key() and stripe_price_id() and public_app_url())
    if configured and not _configured_mode_is_valid(livemode=stripe_key_is_live()):
        return False
    return configured


def webhook_available() -> bool:
    configured = bool(
        stripe_secret_key() and stripe_price_id() and stripe_webhook_secret()
    )
    if configured and not _configured_mode_is_valid(livemode=stripe_key_is_live()):
        return False
    return configured


def _billing_reference(uid: str, client=None):
    client = client or cloud_persistence._firestore_client()
    profile_id = cloud_persistence.profile_document_id_from_uid(uid)
    profile_ref = client.collection(cloud_persistence.PROFILE_COLLECTION).document(
        profile_id
    )
    return profile_ref.collection("billing").document(billing_document_name())


def _internal_access_reference(uid: str, client=None):
    """Return the server-side entitlement document for a verified Firebase user."""

    client = client or cloud_persistence._firestore_client()
    profile_id = cloud_persistence.profile_document_id_from_uid(uid)
    profile_ref = client.collection(cloud_persistence.PROFILE_COLLECTION).document(
        profile_id
    )
    return profile_ref.collection("entitlements").document(INTERNAL_ACCESS_DOCUMENT)


def _free_usage_reference(uid: str, client=None):
    """Return the account-bound free Natural Language usage document."""

    client = client or cloud_persistence._firestore_client()
    profile_id = cloud_persistence.profile_document_id_from_uid(uid)
    profile_ref = client.collection(cloud_persistence.PROFILE_COLLECTION).document(
        profile_id
    )
    return profile_ref.collection("usage").document(FREE_USAGE_DOCUMENT)


def load_billing_state(uid: str, client=None) -> dict[str, Any]:
    if not str(uid or "").strip():
        return {}
    snapshot = _billing_reference(uid, client=client).get()
    return snapshot.to_dict() or {} if snapshot.exists else {}


def load_internal_access_state(uid: str, client=None) -> dict[str, Any]:
    """Load a manually granted, account-bound entitlement from Firestore."""

    if not str(uid or "").strip():
        return {}
    snapshot = _internal_access_reference(uid, client=client).get()
    return snapshot.to_dict() or {} if snapshot.exists else {}


def free_prompt_usage_state(state: Any) -> dict[str, int | bool]:
    """Normalize persisted free usage into a small UI-safe state object."""

    raw_used = state.get("used", 0) if isinstance(state, dict) else 0
    try:
        used = int(raw_used)
    except (TypeError, ValueError):
        used = 0
    used = max(0, used)
    remaining = max(0, FREE_NL_PROMPT_LIMIT - used)
    return {
        "used": used,
        "limit": FREE_NL_PROMPT_LIMIT,
        "remaining": remaining,
        "available": remaining > 0,
    }


def load_free_prompt_usage(uid: str, client=None) -> dict[str, int | bool]:
    if not str(uid or "").strip():
        return free_prompt_usage_state({})
    snapshot = _free_usage_reference(uid, client=client).get()
    state = snapshot.to_dict() or {} if snapshot.exists else {}
    return free_prompt_usage_state(state)


def claim_free_nl_prompt(uid: str, client=None) -> dict[str, int | bool]:
    """Atomically consume one free prompt, returning allowed=False when exhausted."""

    from google.cloud import firestore

    normalized_uid = str(uid or "").strip()
    if not normalized_uid:
        raise ValueError("A verified Firebase user is required.")
    client = client or cloud_persistence._firestore_client()
    usage_ref = _free_usage_reference(normalized_uid, client=client)
    transaction = client.transaction()

    @firestore.transactional
    def commit(transaction):
        snapshot = usage_ref.get(transaction=transaction)
        current = snapshot.to_dict() or {} if snapshot.exists else {}
        usage = free_prompt_usage_state(current)
        if not usage["available"]:
            return {**usage, "allowed": False}

        used = int(usage["used"]) + 1
        updated = free_prompt_usage_state({"used": used})
        transaction.set(
            usage_ref,
            {
                "used": used,
                "limit": FREE_NL_PROMPT_LIMIT,
                "updated_at": datetime.now(timezone.utc).isoformat(
                    timespec="seconds"
                ),
            },
            merge=True,
        )
        return {**updated, "allowed": True}

    return commit(transaction)


def internal_access_tier(state: Any) -> str:
    """Return a trusted internal tier or ACCESS_NONE for malformed grants."""

    if not isinstance(state, dict) or not bool(state.get("active")):
        return ACCESS_NONE
    tier = str(state.get("tier", "")).strip().lower()
    if tier != ACCESS_PREMIUM_PLUS:
        return ACCESS_NONE
    return tier


def paid_subscription_is_active(state: Any) -> bool:
    if not isinstance(state, dict):
        return False
    if str(state.get("status", "")).strip().lower() != PAID_ACCESS_STATUS:
        return False
    expected_price = stripe_price_id()
    if not expected_price or str(state.get("stripe_price_id", "")) != expected_price:
        return False
    if not _configured_mode_is_valid(livemode=bool(state.get("livemode"))):
        return False
    return True


def resolve_access_tier(
    *,
    beta_access_granted: bool,
    billing_state: Any,
    internal_access_state: Any = None,
) -> str:
    internal_tier = internal_access_tier(internal_access_state)
    if internal_tier != ACCESS_NONE:
        return internal_tier
    if beta_access_granted:
        return ACCESS_BETA
    if paid_subscription_is_active(billing_state):
        return ACCESS_SUBSCRIBER
    return ACCESS_FREE


def can_access_live_terminal(access_tier: str) -> bool:
    """Only private beta and Premium+ accounts may open the Live Terminal."""

    return str(access_tier) in {ACCESS_BETA, ACCESS_PREMIUM_PLUS}


def workspace_options_for_access_tier(access_tier: str) -> list[str]:
    if str(access_tier) == ACCESS_NONE:
        return []
    if str(access_tier) == ACCESS_FREE:
        return ["LiteScript", "Education", "LiteScript Academy"]
    options = list(NON_LIVE_WORKSPACES)
    if str(access_tier) == ACCESS_PREMIUM_PLUS:
        options.insert(0, "Agent Mode")
    if can_access_live_terminal(access_tier):
        options.insert(4, "Live Terminal")
    return options


def _stripe_module():
    import stripe

    stripe.api_key = stripe_secret_key()
    stripe.api_version = STRIPE_API_VERSION
    return stripe


def _require_checkout_configuration() -> tuple[Any, str]:
    secret = stripe_secret_key()
    price_id = stripe_price_id()
    if not secret or not price_id:
        raise BillingConfigurationError("Stripe Checkout is not configured yet.")
    return _stripe_module(), price_id


def _object_value(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def billing_state_matches_checkout_config(
    state: Any,
    *,
    price_id: str | None = None,
) -> bool:
    """Return whether stored billing state belongs to the current Stripe mode/Price."""

    if not isinstance(state, dict):
        return False
    expected_price = str(price_id or stripe_price_id()).strip()
    if not expected_price:
        return False
    return (
        str(state.get("stripe_price_id", "")).strip() == expected_price
        and bool(state.get("livemode")) == stripe_key_is_live()
    )


def validate_configured_price(stripe_module=None) -> Any:
    stripe_module, price_id = (
        (stripe_module, stripe_price_id())
        if stripe_module is not None
        else _require_checkout_configuration()
    )
    if not price_id:
        raise BillingConfigurationError("STRIPE_PRICE_ID is missing.")
    price = stripe_module.Price.retrieve(price_id)
    recurring = _object_value(price, "recurring", {}) or {}
    if str(_object_value(price, "currency", "")).lower() != EXPECTED_CURRENCY:
        raise BillingConfigurationError("The Stripe Price must use EUR.")
    if int(_object_value(price, "unit_amount", 0) or 0) != EXPECTED_UNIT_AMOUNT:
        raise BillingConfigurationError("The Stripe Price must be exactly EUR 6.99.")
    if str(_object_value(recurring, "interval", "")) != EXPECTED_INTERVAL:
        raise BillingConfigurationError("The Stripe Price must recur monthly.")
    if not bool(_object_value(price, "active", False)):
        raise BillingConfigurationError("The configured Stripe Price is inactive.")
    price_is_live = bool(_object_value(price, "livemode", False))
    if not _configured_mode_is_valid(livemode=price_is_live):
        required_mode = "test" if stripe_test_mode_required() else "live"
        raise BillingConfigurationError(
            f"The configured Stripe Price is not a {required_mode}-mode Price."
        )
    return price


def create_checkout_session(
    uid: str,
    email: str,
    billing_state: dict[str, Any] | None = None,
) -> str:
    stripe_module, price_id = _require_checkout_configuration()
    validate_configured_price(stripe_module)
    normalized_uid = str(uid or "").strip()
    if not normalized_uid:
        raise ValueError("An authenticated Firebase user is required.")

    state = billing_state or {}
    existing_status = str(state.get("status", "")).strip().lower()
    state_matches_current_checkout = billing_state_matches_checkout_config(
        state,
        price_id=price_id,
    )
    if (
        state_matches_current_checkout
        and existing_status in {"active", "trialing", "past_due", "unpaid", "paused"}
    ):
        raise BillingConfigurationError(
            "This account already has a subscription. Use Manage billing instead."
        )

    success_query = urlencode({"billing": "success"})
    cancel_query = urlencode({"billing": "cancelled"})
    metadata = {
        "firebase_uid": normalized_uid,
        "pocketquant_access_tier": ACCESS_SUBSCRIBER,
    }
    managed_payments_enabled = _env_bool("STRIPE_MANAGED_PAYMENTS_ENABLED")
    parameters: dict[str, Any] = {
        "mode": "subscription",
        "integration_identifier": (
            "pocketquant_"
            + "".join(secrets.choice(string.ascii_lowercase) for _ in range(8))
        ),
        "line_items": [{"price": price_id, "quantity": 1}],
        "client_reference_id": normalized_uid,
        "metadata": metadata,
        "subscription_data": {"metadata": metadata},
        "success_url": f"{public_app_url()}/?{success_query}",
        "cancel_url": f"{public_app_url()}/?{cancel_query}",
        "billing_address_collection": "required",
        "allow_promotion_codes": False,
    }
    if managed_payments_enabled:
        parameters["managed_payments"] = {"enabled": True}
    else:
        parameters["custom_text"] = {
            "submit": {
                "message": (
                    "PocketQuant provides historical simulations and research "
                    "tools, not investment advice. Live Terminal access is not "
                    "included in this subscription."
                )
            }
        }
    if _env_bool("STRIPE_REQUIRE_TERMS_ACCEPTANCE", default=True):
        parameters["consent_collection"] = {"terms_of_service": "required"}
    customer_id = (
        str(state.get("stripe_customer_id", "")).strip()
        if state_matches_current_checkout
        else ""
    )
    if customer_id:
        parameters["customer"] = customer_id
    elif str(email or "").strip():
        parameters["customer_email"] = str(email).strip()
    automatic_tax_enabled = _env_bool("STRIPE_AUTOMATIC_TAX_ENABLED")
    if managed_payments_enabled and automatic_tax_enabled:
        raise BillingConfigurationError(
            "Managed Payments handles indirect tax; STRIPE_AUTOMATIC_TAX_ENABLED "
            "must be false."
        )
    if automatic_tax_enabled:
        parameters["automatic_tax"] = {"enabled": True}
        parameters["tax_id_collection"] = {"enabled": True}

    session = stripe_module.checkout.Session.create(**parameters)
    checkout_url = str(_object_value(session, "url", "") or "").strip()
    if not checkout_url.startswith("https://checkout.stripe.com/"):
        raise RuntimeError("Stripe did not return a valid Checkout URL.")
    return checkout_url


def subscription_state_from_object(
    subscription: Any,
    *,
    event_id: str,
    event_type: str,
    event_created: int | None = None,
    livemode: bool,
) -> tuple[str, dict[str, Any]]:
    metadata = _object_value(subscription, "metadata", {}) or {}
    uid = str(_object_value(metadata, "firebase_uid", "") or "").strip()
    if not uid:
        raise ValueError("Stripe subscription metadata has no Firebase UID.")

    items = _object_value(_object_value(subscription, "items", {}), "data", []) or []
    price_id = ""
    if items:
        price = _object_value(items[0], "price", {}) or {}
        price_id = str(_object_value(price, "id", "") or "")

    state = {
        "status": str(_object_value(subscription, "status", "") or "").lower(),
        "stripe_customer_id": str(
            _object_value(subscription, "customer", "") or ""
        ),
        "stripe_subscription_id": str(_object_value(subscription, "id", "") or ""),
        "stripe_price_id": price_id,
        "cancel_at_period_end": bool(
            _object_value(subscription, "cancel_at_period_end", False)
        ),
        "current_period_end": _object_value(
            subscription, "current_period_end", None
        ),
        "livemode": bool(livemode),
        "last_event_id": str(event_id),
        "last_event_type": str(event_type),
        "stripe_event_created": int(event_created or 0),
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return uid, state


def persist_subscription_state(
    uid: str,
    state: dict[str, Any],
    *,
    event_id: str,
    client=None,
) -> bool:
    """Persist once per Stripe event. Returns False for a duplicate delivery."""

    from google.cloud import firestore

    client = client or cloud_persistence._firestore_client()
    event_ref = client.collection(webhook_event_collection_name()).document(
        str(event_id)
    )
    billing_ref = _billing_reference(uid, client=client)
    transaction = client.transaction()

    @firestore.transactional
    def commit(transaction):
        if event_ref.get(transaction=transaction).exists:
            return False

        current_snapshot = billing_ref.get(transaction=transaction)
        current_state = (
            current_snapshot.to_dict() or {} if current_snapshot.exists else {}
        )
        current_created = int(current_state.get("stripe_event_created", 0) or 0)
        incoming_created = int(state.get("stripe_event_created", 0) or 0)
        applied = incoming_created >= current_created
        if applied:
            transaction.set(billing_ref, dict(state), merge=True)
        transaction.set(
            event_ref,
            {
                "profile_id": cloud_persistence.profile_document_id_from_uid(uid),
                "event_type": str(state.get("last_event_type", "")),
                "stripe_event_created": incoming_created,
                "applied": applied,
                "processed_at": datetime.now(timezone.utc).isoformat(
                    timespec="seconds"
                ),
            },
        )
        return True

    return bool(commit(transaction))


def process_verified_stripe_event(event: Any, client=None) -> bool:
    event_id = str(_object_value(event, "id", "") or "").strip()
    event_type = str(_object_value(event, "type", "") or "").strip()
    event_created = int(_object_value(event, "created", 0) or 0)
    livemode = bool(_object_value(event, "livemode", False))
    data_object = _object_value(_object_value(event, "data", {}), "object", {}) or {}
    if not event_id:
        raise ValueError("Stripe event has no ID.")

    subscription = None
    if event_type in {
        "customer.subscription.created",
        "customer.subscription.updated",
        "customer.subscription.deleted",
        "customer.subscription.paused",
        "customer.subscription.resumed",
    }:
        subscription = data_object
    elif event_type == "checkout.session.completed":
        if str(_object_value(data_object, "mode", "")) != "subscription":
            return False
        subscription_id = str(
            _object_value(data_object, "subscription", "") or ""
        ).strip()
        if not subscription_id:
            return False
        subscription = _stripe_module().Subscription.retrieve(subscription_id)
    else:
        return False

    uid, state = subscription_state_from_object(
        subscription,
        event_id=event_id,
        event_type=event_type,
        event_created=event_created,
        livemode=livemode,
    )
    return persist_subscription_state(
        uid,
        state,
        event_id=event_id,
        client=client,
    )
