"""Public Stripe webhook endpoint for PocketQuant subscriptions."""

from __future__ import annotations

import logging
import os

from flask import Flask, jsonify, request

import billing_service


app = Flask(__name__)
LOGGER = logging.getLogger(__name__)


@app.get("/health")
def health():
    configured = billing_service.webhook_available()
    return jsonify({"ok": True, "stripe_configured": configured}), 200


@app.post("/stripe/webhook")
def stripe_webhook():
    endpoint_secret = billing_service.stripe_webhook_secret()
    if not endpoint_secret:
        return jsonify({"error": "Webhook is not configured."}), 503

    payload = request.get_data(cache=False, as_text=False)
    signature = request.headers.get("Stripe-Signature", "")
    try:
        import stripe

        event = stripe.Webhook.construct_event(
            payload,
            signature,
            endpoint_secret,
            tolerance=300,
        )
    except (ValueError, stripe.error.SignatureVerificationError):
        return jsonify({"error": "Invalid Stripe signature."}), 400

    try:
        processed = billing_service.process_verified_stripe_event(event)
    except Exception:
        LOGGER.exception("Stripe webhook processing failed")
        return jsonify({"error": "Webhook processing failed."}), 500
    return jsonify({"received": True, "processed": bool(processed)}), 200


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8080")),
    )
