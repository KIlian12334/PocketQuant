"""Durable Premium+ execution worker; intended for a single always-on instance."""

from __future__ import annotations

import json
import math
import os
import threading
import time
import traceback
from datetime import datetime, timezone

from flask import Flask, jsonify
from google.cloud import firestore, secretmanager

import cloud_persistence
import coinbase_ws_engine
from coinbase_execution import CoinbaseAdvancedClient
from execution_control import DEPLOYMENT_COLLECTION


PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT", "betatest-pocketquant")
PROFILE_ID = os.environ["POCKETQUANT_EXECUTION_PROFILE_ID"]
SECRET_ID = os.getenv("POCKETQUANT_COINBASE_SECRET", "pocketquant-coinbase-kilian-klimenta")
POLL_SECONDS = max(5.0, float(os.getenv("POCKETQUANT_EXECUTOR_POLL_SECONDS", "30")))
EVALUATION_SECONDS = max(
    5.0,
    float(os.getenv("POCKETQUANT_EXECUTOR_EVALUATION_SECONDS", str(POLL_SECONDS))),
)

app = Flask(__name__)
manager = coinbase_ws_engine.CoinbaseMultiStrategyManager()
runtime: dict[str, dict] = {}
portfolio_runtime: dict[str, dict] = {}
worker_state = {
    "started": False,
    "last_cycle": None,
    "error": "",
    "poll_seconds": POLL_SECONDS,
    "evaluation_seconds": EVALUATION_SECONDS,
}


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _finite_float(value, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    return number if math.isfinite(number) else float(default)


def _profile_ref():
    return cloud_persistence._firestore_client().collection(
        cloud_persistence.PROFILE_COLLECTION
    ).document(PROFILE_ID)


def _coinbase_client() -> CoinbaseAdvancedClient:
    name = f"projects/{PROJECT_ID}/secrets/{SECRET_ID}/versions/latest"
    payload = secretmanager.SecretManagerServiceClient().access_secret_version(
        request={"name": name}
    ).payload.data
    return CoinbaseAdvancedClient.from_secret_payload(payload)


def _verify_integration() -> dict:
    permissions = _coinbase_client().permissions()
    valid = bool(permissions.get("can_view") and permissions.get("can_trade"))
    safe = valid and not bool(permissions.get("can_transfer"))
    state = {
        "credential_verified": valid,
        "execution_ready": safe,
        "can_view": bool(permissions.get("can_view")),
        "can_trade": bool(permissions.get("can_trade")),
        "can_transfer": bool(permissions.get("can_transfer")),
        "portfolio_uuid": str(permissions.get("portfolio_uuid") or ""),
        "verified_at": _now(),
        "setup_state": "ready" if safe else "unsafe_permissions",
    }
    _profile_ref().collection("integrations").document("coinbase").set(state, merge=True)
    return state


def _set(doc_ref, **updates):
    updates["updated_at"] = _now()
    doc_ref.set(updates, merge=True)


def _submit_transition(doc_ref, config: dict, snapshot: dict, desired_open: bool):
    mode = str(config.get("mode", "paper"))
    current_open = bool(config.get("position_open", False))
    base_size = _finite_float(config.get("position_base_size"))
    entry_price = _finite_float(config.get("entry_price"))
    realized_pnl = _finite_float(config.get("realized_pnl"))
    if config.get("pending_order_id"):
        client = _coinbase_client()
        order = (client.get_order(str(config["pending_order_id"])).get("order") or {})
        status = str(order.get("status", "")).upper()
        if status in {"FILLED", "CANCELLED", "EXPIRED", "FAILED"}:
            side = str(config.get("pending_order_side", "")).upper()
            filled_size = _finite_float(order.get("filled_size"))
            filled = status == "FILLED" and filled_size > 0
            position_open = (side == "BUY" and filled) or (current_open and side != "SELL")
            doc_ref.collection("orders").document(str(config["pending_order_id"])).set(
                {"status": status, "filled_size": filled_size, "updated_at": _now()}, merge=True
            )
            _set(
                doc_ref, pending_order_id=firestore.DELETE_FIELD,
                pending_order_side=firestore.DELETE_FIELD,
                position_open=position_open,
                position_base_size=filled_size if side == "BUY" and filled else (0.0 if side == "SELL" and filled else base_size),
                status="running" if filled else "order_failed",
            )
        return
    if desired_open == current_open:
        return
    price = _finite_float(snapshot.get("latest_price"))
    if price <= 0 or not math.isfinite(price):
        return
    side = "BUY" if desired_open else "SELL"
    quote_size = _finite_float(config.get("quote_size"), 10.0)
    event = {"side": side, "mode": mode, "price": price, "time": _now()}
    if mode == "paper":
        if desired_open:
            base_size = quote_size / price
            entry_price = price
            pnl = 0.0
        else:
            pnl = (price - entry_price) * base_size if entry_price > 0 else 0.0
            realized_pnl += pnl
        event["base_size"] = base_size
        event["pnl"] = pnl
        doc_ref.collection("orders").document().set(event)
        updates = {
            "position_open": desired_open,
            "position_base_size": base_size if desired_open else 0.0,
            "entry_price": entry_price if desired_open else firestore.DELETE_FIELD,
            "realized_pnl": realized_pnl,
            "unrealized_pnl": 0.0,
            "paper_equity": quote_size + realized_pnl,
            "last_order": event,
            "status": "running",
        }
        _set(doc_ref, **updates)
        return

    integration = _profile_ref().collection("integrations").document("coinbase").get().to_dict() or {}
    if not (config.get("live_armed") and integration.get("execution_enabled") and
            integration.get("execution_ready")):
        _set(doc_ref, status="live_locked", last_error="Live execution is not armed and verified.")
        return
    limits = config.get("limits") or {}
    if quote_size > float(limits.get("max_quote_per_order", 10.0)):
        raise RuntimeError("Order exceeds max_quote_per_order.")
    client = _coinbase_client()
    result = client.create_market_order(
        product_id=config["product_id"], side=side,
        quote_size=quote_size if side == "BUY" else None,
        base_size=base_size if side == "SELL" else None,
    )
    response = result.get("success_response") or {}
    order_id = str(response.get("order_id", ""))
    if not order_id:
        raise RuntimeError("Coinbase accepted the request without returning an order ID.")
    event.update({"order_id": order_id, "raw_status": "submitted"})
    doc_ref.collection("orders").document(order_id).set(event)
    _set(doc_ref, pending_order_id=order_id, pending_order_side=side,
         last_order=event, status="order_pending")


def _cycle():
    collection = _profile_ref().collection(DEPLOYMENT_COLLECTION)
    documents = {item.id: (item.reference, item.to_dict() or {}) for item in collection.stream()}
    for deployment_id in list(runtime):
        if deployment_id not in documents or not documents[deployment_id][1].get("active"):
            manager.remove(deployment_id)
            runtime.pop(deployment_id, None)
    for deployment_id, (doc_ref, config) in documents.items():
        if not config.get("active") or config.get("kill_switch"):
            manager.remove(deployment_id)
            runtime.pop(deployment_id, None)
            _set(doc_ref, status="stopped")
            continue
        strategy = cloud_persistence._firestore_decode(config.get("strategy_payload", {}))
        strategy_signature = json.dumps(strategy, sort_keys=True, separators=(",", ":"))
        if (
            deployment_id not in runtime
            or runtime[deployment_id].get("strategy_signature") != strategy_signature
        ):
            if deployment_id in runtime:
                manager.remove(deployment_id)
            manager.deploy_strategy(
                deployment_id=deployment_id, strategy_payload=strategy,
                product_id=config["product_id"], interval=config["interval"],
                source_label=config.get("source_label", "Strategy"),
                evaluation_interval_seconds=EVALUATION_SECONDS,
            )
            runtime[deployment_id] = {
                "started_at": _now(),
                "strategy_signature": strategy_signature,
            }
            _set(doc_ref, status="starting", worker_started_at=_now())
    portfolio_rows: dict[str, list[dict]] = {}
    for item in manager.snapshot_all():
        deployment_id = item["deployment_id"]
        if deployment_id not in documents:
            continue
        doc_ref, config = documents[deployment_id]
        snapshot = item.get("snapshot") or {}
        final_state = snapshot.get("final_state") or {}
        evaluation_ready = (
            str(snapshot.get("status") or "").lower() == "connected"
            and isinstance(final_state, dict)
            and bool(final_state)
        )
        desired_open = (
            int(_finite_float(final_state.get("open_trade_count"))) > 0
            if evaluation_ready else bool(config.get("position_open"))
        )
        latest_price = _finite_float(snapshot.get("latest_price"))
        position_open = bool(config.get("position_open"))
        base_size = _finite_float(config.get("position_base_size"))
        entry_price = _finite_float(config.get("entry_price"))
        realized_pnl = _finite_float(config.get("realized_pnl"))
        unrealized_pnl = (
            (latest_price - entry_price) * base_size
            if position_open and latest_price > 0 and entry_price > 0
            else 0.0
        )
        _set(
            doc_ref, status=str(snapshot.get("status") or "starting"),
            connected=bool(snapshot.get("connected")),
            latest_price=latest_price,
            evaluation_latency_ms=_finite_float(snapshot.get("last_eval_duration_ms")),
            last_market_message=str(snapshot.get("last_message_time") or ""),
            last_evaluation=str(snapshot.get("last_eval_time") or ""),
            processed_trade_count=int(snapshot.get("processed_trade_count") or 0),
            desired_position="long" if desired_open else "flat",
            realized_pnl=realized_pnl,
            unrealized_pnl=unrealized_pnl,
            paper_equity=_finite_float(config.get("quote_size"), 10.0) + realized_pnl + unrealized_pnl,
            last_error=str(snapshot.get("error") or "")[:2000],
        )
        if evaluation_ready:
            _submit_transition(doc_ref, config, snapshot, desired_open)
        portfolio_id = str(config.get("portfolio_id") or "").strip()
        if portfolio_id:
            portfolio_rows.setdefault(portfolio_id, []).append({
                "deployment_id": deployment_id,
                "product_id": str(config.get("product_id") or ""),
                "quote_size": _finite_float(config.get("quote_size")),
                "allocation_pct": _finite_float(config.get("allocation_pct")),
                "connected": bool(snapshot.get("connected")),
                "position_open": position_open,
                "latest_price": latest_price,
                "base_size": base_size,
                "realized_pnl": realized_pnl,
                "unrealized_pnl": unrealized_pnl,
                "equity": float(config.get("quote_size", 0.0)) + realized_pnl + unrealized_pnl,
            })

    bucket_seconds = int(time.time() // 30 * 30)
    for portfolio_id, rows in portfolio_rows.items():
        portfolio_ref = _profile_ref().collection("execution_portfolios").document(portfolio_id)
        equity = sum(float(row["equity"]) for row in rows)
        starting_equity = sum(float(row["quote_size"]) for row in rows)
        gross_exposure = sum(
            float(row["base_size"]) * float(row["latest_price"])
            for row in rows if row["position_open"]
        )
        previous = portfolio_runtime.get(portfolio_id)
        if previous is None:
            persisted = portfolio_ref.get().to_dict() or {}
            previous = {"peak_equity": float(persisted.get("peak_equity") or starting_equity or equity)}
        peak_equity = max(float(previous.get("peak_equity") or 0.0), equity)
        portfolio_runtime[portfolio_id] = {"peak_equity": peak_equity}
        drawdown_pct = ((equity / peak_equity) - 1.0) * 100.0 if peak_equity > 0 else 0.0
        state = {
            "portfolio_id": portfolio_id,
            "status": "running" if all(row["connected"] for row in rows) else "starting",
            "strategy_count": len(rows),
            "connected_count": sum(bool(row["connected"]) for row in rows),
            "open_position_count": sum(bool(row["position_open"]) for row in rows),
            "starting_equity": starting_equity,
            "equity": equity,
            "peak_equity": peak_equity,
            "drawdown_pct": drawdown_pct,
            "gross_exposure": gross_exposure,
            "realized_pnl": sum(float(row["realized_pnl"]) for row in rows),
            "unrealized_pnl": sum(float(row["unrealized_pnl"]) for row in rows),
            "latest_prices": {
                row["product_id"]: float(row["latest_price"])
                for row in rows if row["product_id"] and row["latest_price"] > 0
            },
            "deployment_ids": [row["deployment_id"] for row in rows],
            "updated_at": _now(),
        }
        portfolio_ref.set(state, merge=True)
        portfolio_ref.collection("samples").document(str(bucket_seconds)).set({
            "timestamp": datetime.fromtimestamp(bucket_seconds, timezone.utc).isoformat(),
            "equity": equity,
            "drawdown_pct": drawdown_pct,
            "gross_exposure": gross_exposure,
            "realized_pnl": state["realized_pnl"],
            "unrealized_pnl": state["unrealized_pnl"],
            "open_position_count": state["open_position_count"],
        })


def _run():
    worker_state["started"] = True
    print(
        f"Execution worker started: poll={POLL_SECONDS:.0f}s evaluation={EVALUATION_SECONDS:.0f}s",
        flush=True,
    )
    try:
        _verify_integration()
    except Exception as exc:
        worker_state["error"] = f"Credential verification failed: {exc}"
        print(worker_state["error"], flush=True)
        _profile_ref().collection("integrations").document("coinbase").set(
            {
                "credential_verified": False,
                "execution_ready": False,
                "setup_state": "verification_failed",
                "verification_error": str(exc)[:500],
                "verified_at": _now(),
            },
            merge=True,
        )
    while True:
        try:
            _cycle()
            worker_state.update(last_cycle=_now(), error="")
            _profile_ref().collection("execution_system").document("worker").set({
                "status": "running",
                "last_cycle": worker_state["last_cycle"],
                "last_error": "",
                "poll_seconds": POLL_SECONDS,
                "evaluation_seconds": EVALUATION_SECONDS,
                "deployment_count": len(runtime),
            }, merge=True)
        except Exception as exc:
            worker_state["error"] = f"{exc}\n{traceback.format_exc()}"
            print(worker_state["error"], flush=True)
            try:
                _profile_ref().collection("execution_system").document("worker").set({
                    "status": "error",
                    "last_error": str(exc)[:1000],
                    "updated_at": _now(),
                }, merge=True)
            except Exception:
                pass
        time.sleep(POLL_SECONDS)


@app.get("/healthz")
def healthz():
    return jsonify({"ok": True, **worker_state})


threading.Thread(target=_run, name="premium-plus-executor", daemon=True).start()
