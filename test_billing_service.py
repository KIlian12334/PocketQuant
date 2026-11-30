from types import SimpleNamespace

import billing_service
import billing_webhook


class FakeStripe:
    class Price:
        retrieved = []

        @classmethod
        def retrieve(cls, price_id):
            cls.retrieved.append(price_id)
            return {
                "id": price_id,
                "active": True,
                "livemode": billing_service.stripe_key_is_live(),
                "currency": "eur",
                "unit_amount": 699,
                "recurring": {"interval": "month"},
            }

    class CheckoutSession:
        created = []

        @classmethod
        def create(cls, **kwargs):
            cls.created.append(kwargs)
            return {"url": "https://checkout.stripe.com/c/pay/test"}

    class PortalSession:
        created = []

        @classmethod
        def create(cls, **kwargs):
            cls.created.append(kwargs)
            return {"url": "https://billing.stripe.com/p/session/test"}

    checkout = SimpleNamespace(Session=CheckoutSession)
    billing_portal = SimpleNamespace(Session=PortalSession)


def configure_billing(monkeypatch):
    monkeypatch.setenv("STRIPE_SECRET_KEY", "sk_test_example")
    monkeypatch.setenv("STRIPE_PRICE_ID", "price_monthly_699")
    monkeypatch.setenv(
        "POCKETQUANT_PUBLIC_URL",
        "https://betatest-rlgvv5jadq-ew.a.run.app",
    )


def test_subscription_access_never_includes_live_terminal(monkeypatch):
    configure_billing(monkeypatch)
    paid = {
        "status": "active",
        "stripe_price_id": "price_monthly_699",
        "livemode": True,
    }

    tier = billing_service.resolve_access_tier(
        beta_access_granted=False,
        billing_state=paid,
    )

    assert tier == billing_service.ACCESS_SUBSCRIBER
    assert billing_service.can_access_live_terminal(tier) is False
    assert "Live Terminal" not in billing_service.workspace_options_for_access_tier(tier)
    assert "LiteScript" in billing_service.workspace_options_for_access_tier(tier)
    assert "DSL Coding" not in billing_service.workspace_options_for_access_tier(tier)
    assert "Education" in billing_service.workspace_options_for_access_tier(tier)
    assert "Live Terminal" in billing_service.workspace_options_for_access_tier(
        billing_service.ACCESS_BETA
    )


def test_active_premium_plus_grant_has_private_beta_access(monkeypatch):
    configure_billing(monkeypatch)
    paid = {
        "status": "active",
        "stripe_price_id": "price_monthly_699",
        "livemode": True,
    }

    tier = billing_service.resolve_access_tier(
        beta_access_granted=False,
        billing_state=paid,
        internal_access_state={"active": True, "tier": "premium_plus"},
    )

    assert tier == billing_service.ACCESS_PREMIUM_PLUS
    assert billing_service.can_access_live_terminal(tier) is True
    assert "Live Terminal" in billing_service.workspace_options_for_access_tier(tier)


def test_authenticated_account_without_entitlement_gets_litescript_learning_access(monkeypatch):
    configure_billing(monkeypatch)

    tier = billing_service.resolve_access_tier(
        beta_access_granted=False,
        billing_state={},
        internal_access_state={},
    )

    assert tier == billing_service.ACCESS_FREE
    assert billing_service.workspace_options_for_access_tier(tier) == [
        "LiteScript",
        "Education",
        "LiteScript Academy",
    ]
    assert billing_service.can_access_live_terminal(tier) is False


def test_free_prompt_usage_is_bounded_and_defensive():
    assert billing_service.free_prompt_usage_state({}) == {
        "used": 0,
        "limit": 5,
        "remaining": 5,
        "available": True,
    }
    assert billing_service.free_prompt_usage_state({"used": 3})["remaining"] == 2
    exhausted = billing_service.free_prompt_usage_state({"used": 100})
    assert exhausted["used"] == 100
    assert exhausted["remaining"] == 0
    assert exhausted["available"] is False
    assert billing_service.free_prompt_usage_state({"used": "invalid"})["used"] == 0


def test_free_prompt_claim_stops_atomically_at_five(monkeypatch):
    from google.cloud import firestore

    class Snapshot:
        def __init__(self, state):
            self.exists = bool(state)
            self._state = state

        def to_dict(self):
            return dict(self._state)

    class Reference:
        def __init__(self):
            self.state = {}

        def get(self, transaction=None):
            return Snapshot(self.state)

    class Transaction:
        def set(self, reference, payload, merge=False):
            if not merge:
                reference.state = {}
            reference.state.update(payload)

    reference = Reference()
    client = SimpleNamespace(transaction=lambda: Transaction())
    monkeypatch.setattr(firestore, "transactional", lambda function: function)
    monkeypatch.setattr(
        billing_service,
        "_free_usage_reference",
        lambda uid, client=None: reference,
    )

    claims = [
        billing_service.claim_free_nl_prompt("firebase-user", client=client)
        for _ in range(6)
    ]

    assert [claim["allowed"] for claim in claims] == [True] * 5 + [False]
    assert claims[-1]["used"] == 5
    assert claims[-1]["remaining"] == 0


def test_inactive_or_unknown_internal_grants_are_denied():
    for state in (
        {},
        {"active": False, "tier": "premium_plus"},
        {"active": True, "tier": "administrator"},
    ):
        assert billing_service.internal_access_tier(state) == billing_service.ACCESS_NONE


def test_unpaid_wrong_price_and_cancelled_subscriptions_are_denied(monkeypatch):
    configure_billing(monkeypatch)
    for state in (
        {"status": "past_due", "stripe_price_id": "price_monthly_699"},
        {"status": "unpaid", "stripe_price_id": "price_monthly_699"},
        {"status": "canceled", "stripe_price_id": "price_monthly_699"},
        {"status": "active", "stripe_price_id": "different_price"},
    ):
        assert billing_service.paid_subscription_is_active(state) is False


def test_live_mode_requirement_hides_sandbox_checkout(monkeypatch):
    configure_billing(monkeypatch)
    monkeypatch.setenv("STRIPE_REQUIRE_LIVE_MODE", "true")

    assert billing_service.checkout_available() is False

    monkeypatch.setenv("STRIPE_SECRET_KEY", "rk_live_example")
    assert billing_service.checkout_available() is True


def test_test_mode_requirement_rejects_live_configuration(monkeypatch):
    configure_billing(monkeypatch)
    monkeypatch.setenv("STRIPE_REQUIRE_TEST_MODE", "true")

    assert billing_service.checkout_available() is True

    monkeypatch.setenv("STRIPE_SECRET_KEY", "sk_live_example")
    assert billing_service.checkout_available() is False


def test_staging_billing_namespace_isolated_from_live(monkeypatch):
    monkeypatch.delenv("POCKETQUANT_BILLING_NAMESPACE", raising=False)
    assert billing_service.billing_document_name() == "subscription"
    assert (
        billing_service.webhook_event_collection_name()
        == "pocketquant_stripe_webhook_events"
    )

    monkeypatch.setenv("POCKETQUANT_BILLING_NAMESPACE", "Stripe Staging")
    assert billing_service.billing_document_name() == "subscription_stripe_staging"
    assert (
        billing_service.webhook_event_collection_name()
        == "pocketquant_stripe_webhook_events_stripe_staging"
    )


def test_staging_rejects_live_subscription_state(monkeypatch):
    configure_billing(monkeypatch)
    monkeypatch.setenv("STRIPE_REQUIRE_TEST_MODE", "true")
    live_state = {
        "status": "active",
        "stripe_price_id": "price_monthly_699",
        "livemode": True,
    }
    test_state = dict(live_state, livemode=False)

    assert billing_service.paid_subscription_is_active(live_state) is False
    assert billing_service.paid_subscription_is_active(test_state) is True


def test_checkout_is_exact_subscription_and_carries_firebase_identity(monkeypatch):
    configure_billing(monkeypatch)
    monkeypatch.setattr(billing_service, "_stripe_module", lambda: FakeStripe)
    FakeStripe.CheckoutSession.created.clear()

    url = billing_service.create_checkout_session(
        "firebase-uid-123",
        "trader@example.com",
        {},
    )

    assert url.startswith("https://checkout.stripe.com/")
    parameters = FakeStripe.CheckoutSession.created[-1]
    assert parameters["mode"] == "subscription"
    assert parameters["integration_identifier"].startswith("pocketquant_")
    assert len(parameters["integration_identifier"]) == len("pocketquant_") + 8
    assert parameters["line_items"] == [
        {"price": "price_monthly_699", "quantity": 1}
    ]
    assert parameters["client_reference_id"] == "firebase-uid-123"
    assert parameters["subscription_data"]["metadata"]["firebase_uid"] == (
        "firebase-uid-123"
    )
    assert parameters["customer_email"] == "trader@example.com"
    assert parameters["consent_collection"] == {"terms_of_service": "required"}


def test_existing_problem_subscription_cannot_create_a_duplicate(monkeypatch):
    configure_billing(monkeypatch)
    monkeypatch.setattr(billing_service, "_stripe_module", lambda: FakeStripe)

    try:
        billing_service.create_checkout_session(
            "firebase-uid-123",
            "trader@example.com",
            {
                "status": "past_due",
                "stripe_customer_id": "cus_123",
                "stripe_price_id": "price_monthly_699",
                "livemode": False,
            },
        )
    except billing_service.BillingConfigurationError as exc:
        assert "Manage billing" in str(exc)
    else:
        raise AssertionError("A second Checkout Session must not be created.")


def test_stale_sandbox_subscription_can_migrate_to_live_checkout(monkeypatch):
    configure_billing(monkeypatch)
    monkeypatch.setenv("STRIPE_SECRET_KEY", "sk_live_example")
    monkeypatch.setenv("STRIPE_REQUIRE_LIVE_MODE", "true")
    monkeypatch.setattr(billing_service, "_stripe_module", lambda: FakeStripe)
    FakeStripe.CheckoutSession.created.clear()

    url = billing_service.create_checkout_session(
        "firebase-uid-123",
        "trader@example.com",
        {
            "status": "active",
            "stripe_customer_id": "cus_from_sandbox",
            "stripe_price_id": "price_from_sandbox",
            "livemode": False,
        },
    )

    assert url.startswith("https://checkout.stripe.com/")
    parameters = FakeStripe.CheckoutSession.created[-1]
    assert "customer" not in parameters
    assert parameters["customer_email"] == "trader@example.com"


def test_managed_payments_omits_unsupported_custom_text(monkeypatch):
    configure_billing(monkeypatch)
    monkeypatch.setenv("STRIPE_MANAGED_PAYMENTS_ENABLED", "true")
    monkeypatch.setattr(billing_service, "_stripe_module", lambda: FakeStripe)
    FakeStripe.CheckoutSession.created.clear()

    billing_service.create_checkout_session(
        "firebase-uid-123",
        "trader@example.com",
        {},
    )

    parameters = FakeStripe.CheckoutSession.created[-1]
    assert parameters["managed_payments"] == {"enabled": True}
    assert "custom_text" not in parameters


def test_managed_payments_rejects_automatic_tax(monkeypatch):
    configure_billing(monkeypatch)
    monkeypatch.setenv("STRIPE_MANAGED_PAYMENTS_ENABLED", "true")
    monkeypatch.setenv("STRIPE_AUTOMATIC_TAX_ENABLED", "true")
    monkeypatch.setattr(billing_service, "_stripe_module", lambda: FakeStripe)

    try:
        billing_service.create_checkout_session(
            "firebase-uid-123",
            "trader@example.com",
            {},
        )
    except billing_service.BillingConfigurationError as exc:
        assert "handles indirect tax" in str(exc)
    else:
        raise AssertionError("Managed Payments and automatic tax must not be mixed.")


def test_subscription_event_extracts_price_status_and_uid():
    subscription = {
        "id": "sub_123",
        "customer": "cus_123",
        "status": "active",
        "metadata": {"firebase_uid": "uid_123"},
        "items": {"data": [{"price": {"id": "price_monthly_699"}}]},
        "cancel_at_period_end": False,
        "current_period_end": 1_800_000_000,
    }

    uid, state = billing_service.subscription_state_from_object(
        subscription,
        event_id="evt_123",
        event_type="customer.subscription.updated",
        livemode=True,
    )

    assert uid == "uid_123"
    assert state["status"] == "active"
    assert state["stripe_price_id"] == "price_monthly_699"
    assert state["stripe_customer_id"] == "cus_123"
    assert state["livemode"] is True


def test_webhook_rejects_unsigned_payload(monkeypatch):
    monkeypatch.setenv("STRIPE_WEBHOOK_SECRET", "whsec_test")
    client = billing_webhook.app.test_client()

    response = client.post(
        "/stripe/webhook",
        data=b'{"id":"evt_fake"}',
        headers={"Stripe-Signature": "invalid"},
    )

    assert response.status_code == 400
