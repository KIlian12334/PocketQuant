import contextlib
import copy
import importlib
import io
import json
import logging
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components
from streamlit_sortables import sort_items

import coinbase_live
import coinbase_ws_engine
from advice_safety import InvestmentAdviceSafetyError
import auth_service
import billing_service
import cloud_persistence
import dsl_editor_assistant
import legal_terms
import landing_page
import market_data_router
from backtest_evaluation import (
    DEFAULT_CALIBRATION_PERCENT,
    DEFAULT_TEST_WINDOW,
    MAX_CALIBRATION_PERCENT,
    MAX_TEST_WINDOW_PERCENT,
    MIN_CALIBRATION_PERCENT,
    MIN_TEST_WINDOW_PERCENT,
    evaluate_compiled_frame,
    normalize_evaluation_config,
)
from chart_suite_component import build_chart_suite_html
from quant_course import (
    EDUCATION_CHAPTERS as STRUCTURED_EDUCATION_CHAPTERS,
    REFERENCE_ENTRIES as EDUCATION_REFERENCE_ENTRIES,
)
from litescript_education import (
    DEFAULT_LITESCRIPT,
    LITESCRIPT_CHAPTERS,
    LITESCRIPT_REFERENCE_ENTRIES,
)
from lite_nl_generation import request_litescript
from quant_script import QuantScriptError, compile_litescript
from strategy_generation import (
    CAPABILITY_ADVANCED,
    CAPABILITY_NORMAL,
    CAPABILITY_PORTFOLIO,
    request_strategy,
)
from research_chat_context import build_research_followup_prompt
from research_engine import run_research
from research_explanation import narration_markdown, request_research_explanation
from research_generation import ResearchSafetyError, request_research
from research_workflow import run_research_with_repair


LOGGER = logging.getLogger("pocketquant.frontend")


DEFAULT_PROMPT = (
    "go long once when rsi goes to normal coming from underbought "
    "use stop loss at 4 percent and a trailing take profit activating at 2 percent"
)
ACCESS_GATE_ENABLED = (
    os.getenv(
        "POCKETQUANT_ACCESS_GATE",
        "true" if os.getenv("K_SERVICE") else "false",
    ).strip().lower()
    in {"1", "true", "yes", "on"}
)
MANAGED_SUBSCRIPTION_URL = "https://app.link.com/"
AI_ICON_PATH = Path(__file__).resolve().parent / "assets" / "ai-icon.png"
USER_ICON_PATH = Path(__file__).resolve().parent / "assets" / "user-icon.png"
CODE_ICON_PATH = Path(__file__).resolve().parent / "assets" / "code-icon.png"
AUTH_COMPONENT_PATH = Path(__file__).resolve().parent / "auth_component"
firebase_auth_component = components.declare_component(
    "pocketquant_firebase_auth_v2",
    path=str(AUTH_COMPONENT_PATH),
)

CAPABILITY_MODE_LABELS = {
    CAPABILITY_NORMAL: "Normal",
    CAPABILITY_ADVANCED: "Advanced functions",
    CAPABILITY_PORTFOLIO: "Advanced functions + portfolios and complex multi-asset strategies",
}

STRATEGY_TEMPLATES = {
    "RSI Recovery": {
        "strategy_id": "rsi_recovery_long",
        "direction": "long",
        "comparisons": [
            {
                "id": 1,
                "class": "1",
                "field_a": "(15m_BTC-USD_rsi-14)",
                "operator": "<=",
                "field_b": 30,
                "cross": False,
            },
            {
                "id": 2,
                "class": "2",
                "field_a": "(15m_BTC-USD_rsi-14)",
                "operator": ">",
                "field_b": 30,
                "cross": True,
            },
        ],
        "entry_if": [["(1)_true_1-20-ago_min-1", "(2)_true"]],
        "pause_if": [],
        "exit_if": [],
    },
    "EMA Cross": {
        "strategy_id": "ema_cross_long",
        "direction": "long",
        "comparisons": [
            {
                "id": 1,
                "class": "1",
                "field_a": "(15m_BTC-USD_ema-9)",
                "operator": ">",
                "field_b": "(15m_BTC-USD_ema-21)",
                "cross": True,
            }
        ],
        "entry_if": ["(1)_true"],
        "pause_if": [],
        "exit_if": [],
    },
    "Trend + RSI Filter": {
        "strategy_id": "trend_rsi_filter_long",
        "direction": "long",
        "comparisons": [
            {
                "id": 1,
                "class": "1",
                "field_a": "(15m_BTC-USD_close)",
                "operator": ">",
                "field_b": "(15m_BTC-USD_sma-50)",
                "cross": False,
            },
            {
                "id": 2,
                "class": "2",
                "field_a": "(15m_BTC-USD_rsi-14)",
                "operator": ">=",
                "field_b": 55,
                "cross": False,
            },
        ],
        "entry_if": [["(1)_true", "(2)_true"]],
        "pause_if": [],
        "exit_if": [],
    },
    "Scale-In Pullback": {
        "strategy_id": "scale_in_pullback_long",
        "direction": "long",
        "comparisons": [
            {
                "id": 1,
                "class": "1",
                "field_a": "(15m_BTC-USD_ema-9)",
                "operator": ">",
                "field_b": "(15m_BTC-USD_ema-21)",
                "cross": True,
            }
        ],
        "entry_if": ["(1)_true"],
        "pause_if": [],
        "exit_if": [],
        "active_conditions": {
            "buy_if_all": [
                "rt_setup_active == true",
                "rt_bars_since_setup_entry <= 24",
                "(15m_BTC-USD_close) <= rt_avg_entry_price - 5",
            ],
            "buy_if_any": [],
            "exit_if_all": [],
            "exit_if_any": [],
        },
    },
    "Risk-Managed Recovery": {
        "strategy_id": "risk_managed_rsi_recovery_long",
        "direction": "long",
        "comparisons": [
            {
                "id": 1,
                "class": "1",
                "field_a": "(15m_BTC-USD_rsi-14)",
                "operator": "<=",
                "field_b": 30,
                "cross": False,
            },
            {
                "id": 2,
                "class": "2",
                "field_a": "(15m_BTC-USD_rsi-14)",
                "operator": ">",
                "field_b": 30,
                "cross": True,
            },
        ],
        "entry_if": [["(1)_true_1-20-ago_min-1", "(2)_true"]],
        "pause_if": [],
        "exit_if": [],
        "risk_management": {
            "stop_loss_pct": 3,
            "max_daily_loss_pct": 4,
            "max_weekly_loss_pct": 8,
            "max_monthly_loss_pct": 12,
            "trailing_tp": {
                "activate_at_pct": 2,
                "lock_in_pct": 0,
                "hard_tp_pct": 8,
            },
        },
    },
}

TEMPLATE_DESCRIPTIONS = {
    "RSI Recovery": "Oversold RSI, then buy on the recovery back above 30.",
    "EMA Cross": "Enter when EMA 9 crosses above EMA 21.",
    "Trend + RSI Filter": "Trend filter with close > SMA 50 and RSI >= 55.",
    "Scale-In Pullback": "Initial EMA trend entry with active scale-in on pullbacks.",
    "Risk-Managed Recovery": "RSI recovery entry with per-strategy SL/TP and daily, weekly, monthly loss guards.",
}

EDITOR_THEMES = {
    "Mint Light": {
        "ace": "xcode",
        "description": "Soft, airy light theme with cool mint-leaning accents.",
    },
    "Beige Paper": {
        "ace": "solarized_light",
        "description": "Warm light palette with a paper-like beige feel.",
    },
    "Modern Slate": {
        "ace": "nord_dark",
        "description": "Calm modern dark theme with lower visual noise.",
    },
    "Vibrant Ink": {
        "ace": "vibrant_ink",
        "description": "Bold, saturated dark theme with stronger contrast.",
    },
    "GitHub Light": {
        "ace": "github",
        "description": "Clean familiar light theme with balanced contrast.",
    },
    "Dracula Night": {
        "ace": "dracula",
        "description": "Popular dark theme with punchy but controlled colors.",
    },
}

LLM_MODEL_OPTIONS = {
    "gpt-5": "Highest quality and strongest reasoning, but usually the slowest.",
    "gpt-5-mini": "Balanced default for faster iteration with good reliability.",
    "gpt-5-nano": "Fastest and cheapest, but weakest on complex strategy logic.",
}

REASONING_EFFORT_OPTIONS = {
    "minimal": "Fastest iteration with the smallest completion-token budget.",
    "low": "Faster than default with a bit more care and a larger token budget.",
    "medium": "Balanced reliability, speed, and completion-token budget.",
    "high": "Slowest, with the largest token budget for tricky prompts.",
}

DEFAULT_TEMPLATE_NAME = "RSI Recovery"
DEFAULT_STRATEGY = STRATEGY_TEMPLATES[DEFAULT_TEMPLATE_NAME]
DEFAULT_EDITOR_THEME = "Mint Light"
DEFAULT_LLM_MODEL = "gpt-5"
DEFAULT_REASONING_EFFORT = "minimal"
DEFAULT_MARKET_VIEW_CANDLES = 250
DEFAULT_LIVE_PRODUCT_ID = "BTC-USD"
DEFAULT_LIVE_INTERVAL = "15m"
DEFAULT_LIVE_REFRESH_SECONDS = 2
DEFAULT_LIVE_CANDLE_LIMIT = 300
DEFAULT_LIVE_ORDER_BOOK_DEPTH = 10
MAX_STRATEGY_ITERATION_MEMORY = 7
SUPPORTED_LIVE_INTERVALS = tuple(coinbase_live.COINBASE_INTERVAL_TO_PANDAS_FREQ.keys())
DEFAULT_PORTFOLIO_NAMES = ("Core", "Momentum", "Mean Reversion")


st.set_page_config(page_title="PocketQuant Backtester", layout="wide")


def _legal_links() -> None:
    urls = legal_terms.public_legal_urls(billing_service.public_app_url())
    terms_col, privacy_col, imprint_col, cancel_col = st.columns(4)
    with terms_col:
        st.link_button(
            "Nutzungsbedingungen",
            urls["terms"],
            use_container_width=True,
        )
    with privacy_col:
        st.link_button(
            "Datenschutz",
            urls["privacy"],
            use_container_width=True,
        )
    with imprint_col:
        st.link_button(
            "Impressum",
            urls["imprint"],
            use_container_width=True,
        )
    with cancel_col:
        st.link_button(
            "Verträge bei Link verwalten oder kündigen",
            MANAGED_SUBSCRIPTION_URL,
            use_container_width=True,
        )


def _render_public_legal_page() -> None:
    mode = str(st.query_params.get("legal", "")).strip().lower()
    if mode not in legal_terms.LEGAL_PAGE_MODES:
        return

    profile = legal_terms.load_legal_profile()
    if st.button("← Zurück zu PocketQuant", key="legal_back"):
        st.query_params.clear()
        st.rerun()

    if not legal_terms.legal_profile_is_complete(profile):
        st.title("Rechtliche Informationen")
        st.error(
            "Die Anbieterangaben sind noch nicht vollständig konfiguriert. "
            "Der kostenpflichtige Checkout bleibt deshalb gesperrt."
        )
        st.stop()

    if mode == "terms":
        content = legal_terms.terms_markdown(profile)
        st.markdown(content)
        st.download_button(
            "Nutzungsbedingungen herunterladen",
            data=content.encode("utf-8"),
            file_name="PocketQuant-Nutzungsbedingungen.md",
            mime="text/markdown",
            key="download_terms",
        )
        st.link_button(
            "Vertrag widerrufen",
            "https://support.link.com/topics/sold-through-link",
            use_container_width=True,
        )
    elif mode == "privacy":
        st.markdown(legal_terms.privacy_markdown(profile))
    else:
        st.markdown(legal_terms.imprint_markdown(profile))

    st.divider()
    _legal_links()
    st.stop()


_render_public_legal_page()


def _current_billing_state(*, force: bool = False) -> dict:
    uid = str(st.session_state.get("auth_uid", "")).strip()
    if not uid:
        return {}
    loaded_at = float(st.session_state.get("_billing_state_loaded_at", 0) or 0)
    cached = st.session_state.get("_billing_state")
    if (
        not force
        and isinstance(cached, dict)
        and time.time() - loaded_at < 30
    ):
        return cached
    try:
        state = billing_service.load_billing_state(uid)
    except Exception as exc:
        st.session_state._billing_error = str(exc)
        return cached if isinstance(cached, dict) else {}
    st.session_state._billing_state = state
    st.session_state._billing_state_loaded_at = time.time()
    st.session_state.pop("_billing_error", None)
    return state


def _current_internal_access_state(*, force: bool = False) -> dict:
    uid = str(st.session_state.get("auth_uid", "")).strip()
    if not uid:
        return {}
    loaded_at = float(
        st.session_state.get("_internal_access_state_loaded_at", 0) or 0
    )
    cached = st.session_state.get("_internal_access_state")
    if not force and isinstance(cached, dict) and time.time() - loaded_at < 30:
        return cached
    try:
        state = billing_service.load_internal_access_state(uid)
    except Exception as exc:
        st.session_state._internal_access_error = str(exc)
        return cached if isinstance(cached, dict) else {}
    st.session_state._internal_access_state = state
    st.session_state._internal_access_state_loaded_at = time.time()
    st.session_state.pop("_internal_access_error", None)
    return state


def _current_free_prompt_usage(*, force: bool = False) -> dict:
    uid = str(st.session_state.get("auth_uid", "")).strip()
    if not uid:
        return billing_service.free_prompt_usage_state({})
    loaded_at = float(st.session_state.get("_free_usage_loaded_at", 0) or 0)
    cached = st.session_state.get("_free_prompt_usage")
    if not force and isinstance(cached, dict) and time.time() - loaded_at < 15:
        return cached
    try:
        state = billing_service.load_free_prompt_usage(uid)
    except Exception as exc:
        st.session_state._free_usage_error = str(exc)
        state = {
            "used": billing_service.FREE_NL_PROMPT_LIMIT,
            "limit": billing_service.FREE_NL_PROMPT_LIMIT,
            "remaining": 0,
            "available": False,
            "temporarily_unavailable": True,
        }
    else:
        st.session_state.pop("_free_usage_error", None)
    st.session_state._free_prompt_usage = state
    st.session_state._free_usage_loaded_at = time.time()
    return state


def _current_access_tier(*, force_billing_refresh: bool = False) -> str:
    if not ACCESS_GATE_ENABLED:
        return billing_service.ACCESS_BETA
    previous_tier = str(
        st.session_state.get("_access_tier", billing_service.ACCESS_NONE)
    )
    tier = billing_service.resolve_access_tier(
        beta_access_granted=bool(st.session_state.get("beta_access_granted")),
        billing_state=_current_billing_state(force=force_billing_refresh),
        internal_access_state=_current_internal_access_state(
            force=force_billing_refresh
        ),
    )
    entitlement_read_failed = bool(
        st.session_state.get("_billing_error")
        or st.session_state.get("_internal_access_error")
    )
    verified_tiers = {
        billing_service.ACCESS_BETA,
        billing_service.ACCESS_SUBSCRIBER,
        billing_service.ACCESS_PREMIUM_PLUS,
    }
    if (
        entitlement_read_failed
        and tier == billing_service.ACCESS_FREE
        and previous_tier in verified_tiers
    ):
        st.session_state._access_tier_stale = True
        return previous_tier
    st.session_state._access_tier_stale = False
    st.session_state._access_tier = tier
    return tier


def _can_access_live_terminal() -> bool:
    return billing_service.can_access_live_terminal(_current_access_tier())


def _render_subscription_management() -> None:
    st.link_button(
        "Abo bei Link verwalten oder kündigen",
        MANAGED_SUBSCRIPTION_URL,
        use_container_width=True,
    )
    st.caption(
        "PocketQuant nutzt Stripe Managed Payments. Abonnements, "
        "Zahlungsmethoden und Kündigungen werden sicher über Link verwaltet."
    )


def _profile_plan_details(access_tier: str) -> tuple[str, str]:
    if access_tier == billing_service.ACCESS_SUBSCRIBER:
        billing_state = _current_billing_state()
        billing_status = str(billing_state.get("status", "")).strip().lower()
        if bool(billing_state.get("cancel_at_period_end")):
            return "PocketQuant · €6.99/month", "Ends this billing period"
        status_labels = {
            "active": "Active",
            "trialing": "Trial",
            "past_due": "Payment due",
            "unpaid": "Payment required",
            "paused": "Paused",
            "canceled": "Cancelled",
            "cancelled": "Cancelled",
        }
        return (
            "PocketQuant · €6.99/month",
            status_labels.get(billing_status, billing_status.title() or "Active"),
        )
    if access_tier == billing_service.ACCESS_PREMIUM_PLUS:
        return "Premium+ · private beta", "Active"
    if access_tier == billing_service.ACCESS_BETA:
        return "Beta access", "Active"
    if access_tier == billing_service.ACCESS_FREE:
        usage = _current_free_prompt_usage()
        return "Free preview", f"{int(usage.get('remaining', 0))}/5 prompts left"
    return "No active plan", "Inactive"


@st.dialog(
    "Profile settings",
    width="small",
)
def _profile_settings_dialog() -> None:
    access_tier = _current_access_tier()
    plan_label, plan_status = _profile_plan_details(access_tier)
    account_label = (
        st.session_state.get("auth_display_name")
        or st.session_state.get("auth_email")
        or "Local beta session"
    )
    account_email = str(st.session_state.get("auth_email", "")).strip()

    st.caption("ACCOUNT")
    st.markdown(f"**{account_label}**")
    if account_email and account_email != account_label:
        st.caption(account_email)

    st.divider()
    st.caption("ACCESS")
    plan_col, status_col = st.columns([0.68, 0.32], vertical_alignment="center")
    with plan_col:
        st.markdown(f"**{plan_label}**")
    with status_col:
        st.caption(plan_status)

    if access_tier == billing_service.ACCESS_SUBSCRIBER:
        _render_subscription_management()
        if st.button(
            "Refresh subscription status",
            key="profile_refresh_subscription_status",
            use_container_width=True,
        ):
            _current_billing_state(force=True)
            st.rerun()

    if st.session_state.get("auth_uid") and st.button(
        "Log out",
        key="profile_sign_out",
        use_container_width=True,
    ):
        _autosave_cloud_workspace()
        _sign_out_current_user()
        st.rerun()


PROFILE_NAV_OPTION = "Profile"


def _workspace_display_label(value: str) -> str:
    return {
        "Natural Language": "Describe",
        "Education": "Quant Course",
        "LiteScript Academy": "Learn LiteScript",
    }.get(str(value), str(value))


def _handle_workspace_navigation_change() -> None:
    """Keep Profile button-like while normal entries switch workspaces."""

    selection = str(st.session_state.get("workspace_navigation", "")).strip()
    if selection == PROFILE_NAV_OPTION:
        st.session_state._open_profile_settings = True
        return
    if selection:
        st.session_state.workspace_mode = selection


def _reset_session_for_account_transition() -> None:
    """Remove every account-owned value before another Firebase user can load."""

    for key in list(st.session_state.keys()):
        st.session_state.pop(key, None)
    st.session_state.auth_logout_nonce = str(time.time_ns())


def render_access_gate():
    if not ACCESS_GATE_ENABLED:
        return

    authenticated = bool(st.session_state.get("auth_uid"))
    billing_return = str(st.query_params.get("billing", "")).strip().lower()

    if not authenticated:
        auth_result = landing_page.render_login_landing(
            firebase_auth_component,
            firebase_config=auth_service.firebase_web_config(),
            logout_nonce=str(st.session_state.get("auth_logout_nonce", "")),
            legal_urls=legal_terms.public_legal_urls(
                billing_service.public_app_url()
            ),
        )
        if isinstance(auth_result, dict) and auth_result.get("event") == "authenticated":
            try:
                identity = auth_service.verify_id_token(auth_result.get("idToken", ""))
            except Exception:
                st.error("The sign-in could not be verified. Please try again.")
            else:
                _reset_session_for_account_transition()
                st.session_state.auth_uid = identity["uid"]
                st.session_state.auth_email = identity["email"]
                st.session_state.auth_display_name = identity["display_name"]
                st.session_state.auth_provider = identity["provider"]
                st.session_state.auth_email_verified = identity["email_verified"]
                st.session_state.auth_expires_at = identity["expires_at"]
                st.rerun()
        st.stop()

    _current_access_tier(force_billing_refresh=billing_return == "success")
    if billing_return in {"success", "cancelled"}:
        st.session_state._billing_return_notice = billing_return
        st.query_params.clear()


def _sign_out_current_user() -> None:
    _reset_session_for_account_transition()


render_access_gate()


def _cloud_profile() -> tuple[str, dict] | None:
    if not cloud_persistence.persistence_enabled():
        return None
    uid = str(st.session_state.get("auth_uid", "")).strip()
    if not uid:
        return None
    profile_id = cloud_persistence.profile_document_id_from_uid(uid)
    identity = {
        "display_name": str(
            st.session_state.get("auth_display_name", "")
        ).strip(),
        "email": str(st.session_state.get("auth_email", "")).strip(),
        "provider": str(st.session_state.get("auth_provider", "")).strip(),
    }
    return profile_id, identity


def _load_cloud_workspace_once() -> bool:
    profile = _cloud_profile()
    if profile is None or st.session_state.get("_cloud_workspace_loaded"):
        return True
    profile_id, _ = profile
    try:
        workspace_was_reset = cloud_persistence.consume_workspace_reset(profile_id)
        workspace = (
            None
            if workspace_was_reset
            else cloud_persistence.load_workspace(profile_id)
        )
        cloud_persistence.apply_workspace_to_state(workspace, st.session_state)
        st.session_state._cloud_workspace_loaded = True
        if workspace is not None:
            st.session_state._cloud_last_saved_fingerprint = (
                cloud_persistence.workspace_fingerprint(workspace)
            )
        st.session_state.pop("_cloud_persistence_error", None)
        return True
    except Exception as exc:
        st.session_state._cloud_persistence_error = str(exc)
        LOGGER.exception("Cloud workspace restore failed for profile %s", profile_id[:8])
        return False


def _autosave_cloud_workspace() -> None:
    profile = _cloud_profile()
    if profile is None or not st.session_state.get("_cloud_workspace_loaded"):
        return
    profile_id, identity = profile
    try:
        workspace = cloud_persistence.compact_workspace(st.session_state)
        fingerprint = cloud_persistence.workspace_fingerprint(workspace)
        if not cloud_persistence.workspace_save_required(
            fingerprint,
            st.session_state.get("_cloud_last_saved_fingerprint"),
            st.session_state.get("_cloud_persistence_error"),
        ):
            return
        cloud_persistence.save_workspace(
            profile_id,
            identity,
            workspace,
        )
        st.session_state._cloud_last_saved_fingerprint = fingerprint
        st.session_state._cloud_last_saved_at = datetime.now(timezone.utc).strftime(
            "%H:%M:%S UTC"
        )
        st.session_state.pop("_cloud_persistence_error", None)
    except Exception as exc:
        st.session_state._cloud_persistence_error = str(exc)
        LOGGER.exception("Cloud workspace save failed for profile %s", profile_id[:8])


if not _load_cloud_workspace_once():
    st.error(
        "Your saved workspace could not be restored yet. PocketQuant has not "
        "opened or overwritten a default workspace."
    )
    if st.button("Retry workspace restore", key="retry_cloud_workspace_restore"):
        st.rerun()
    st.stop()
st.markdown(
    """
    <style>
    :root {
        --pq-ink: #101114;
        --pq-muted: #6f727a;
        --pq-line: #e4e5e8;
        --pq-surface: #ffffff;
        --pq-surface-soft: #f7f7f8;
        --pq-nav: #fbfbfc;
        --pq-blue: #5065f5;
        --pq-violet: #9963e9;
        --pq-cyan: #28bfcb;
        --pq-accent: #23252a;
        --pq-accent-hover: #111216;
        --pq-radius: 13px;
        --pq-shadow: 0 1px 2px rgba(25, 29, 45, 0.025);
    }
    html, body, [class*="css"] {
        font-family: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        color: var(--pq-ink);
    }
    .stApp {
        background: #f7f7f8;
    }
    [data-testid="stHeader"] {
        background: rgba(251, 251, 252, 0.94);
        backdrop-filter: blur(18px);
        border-bottom: 1px solid #e6e7e9;
    }
    [data-testid="stAppViewContainer"] > .main {
        background: #ffffff;
    }
    [data-testid="stSidebar"] > div:first-child {
        background: var(--pq-nav);
        border-right: 1px solid #e6e7e9;
    }
    [data-testid="stAppViewContainer"] > .main .block-container {
        width: 100%;
        max-width: none;
        min-height: 100dvh;
        padding: 4.35rem clamp(1rem, 2.4vw, 2.75rem) 1.5rem;
    }
    h1, h2, h3 {
        color: var(--pq-ink);
        letter-spacing: -0.025em;
    }
    h1 {
        font-size: clamp(1.75rem, 3vw, 2.35rem) !important;
        font-weight: 760 !important;
        line-height: 1.12 !important;
    }
    h2, h3 {
        font-weight: 700 !important;
    }
    p, label, .stCaption {
        color: var(--pq-muted);
    }
    .pq-shell {
        border: 1px solid var(--pq-line);
        border-radius: var(--pq-radius);
        padding: 1rem 1.1rem;
        background: var(--pq-surface);
        box-shadow: var(--pq-shadow);
        margin-bottom: 1rem;
    }
    .pq-section-title {
        font-size: 1.18rem;
        font-weight: 750;
        letter-spacing: -0.015em;
        color: var(--pq-ink);
        margin-bottom: 0.2rem;
    }
    .pq-section-subtitle {
        color: var(--pq-muted);
        margin-bottom: 0.5rem;
    }
    .pq-card {
        border: 1px solid var(--pq-line);
        border-radius: var(--pq-radius);
        background: var(--pq-surface);
        padding: 0.85rem 0.95rem;
        box-shadow: var(--pq-shadow);
        margin-bottom: 0.65rem;
        transition: border-color 150ms ease, box-shadow 150ms ease, transform 150ms ease;
    }
    .pq-card:hover {
        border-color: #d5d6da;
        box-shadow: 0 4px 16px rgba(25, 29, 45, 0.045);
        transform: translateY(-1px);
    }
    .pq-card-title {
        font-size: 1rem;
        font-weight: 700;
        color: var(--pq-ink);
        margin-bottom: 0.15rem;
    }
    .pq-card-copy {
        color: var(--pq-muted);
        font-size: 0.92rem;
        margin-bottom: 0.25rem;
    }
    .pq-chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.35rem;
        margin-top: 0.45rem;
    }
    .pq-chip {
        display: inline-flex;
        align-items: center;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        background: #f1f1f1;
        color: #222222;
        font-size: 0.78rem;
        font-weight: 600;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--pq-line) !important;
        border-radius: var(--pq-radius) !important;
        background: #ffffff;
        box-shadow: var(--pq-shadow);
    }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e5e6e8;
        border-radius: 11px;
        padding: 0.8rem 0.9rem;
    }
    [data-testid="stMetricLabel"] {
        color: var(--pq-muted);
        font-size: 0.75rem;
        font-weight: 650;
        letter-spacing: 0.035em;
        text-transform: uppercase;
    }
    [data-testid="stMetricValue"] {
        color: var(--pq-ink);
        font-weight: 720;
        letter-spacing: -0.035em;
    }
    .stButton > button,
    .stDownloadButton > button {
        min-width: 0;
        min-height: 2.35rem;
        overflow: hidden;
        border: 1px solid #e0e1e4;
        border-radius: 9px;
        background: #ffffff;
        color: #34363b;
        font-weight: 640;
        box-shadow: none;
        transition: all 140ms ease;
    }
    .stButton > button:hover,
    .stDownloadButton > button:hover {
        border-color: #d3d4d8;
        background: #f5f5f6;
        color: #16171a;
        box-shadow: none;
    }
    .stButton > button[kind="primary"] {
        border-color: #dedfe3;
        background: #efeff1;
        color: #16171a;
        box-shadow: none;
    }
    .stButton > button[kind="primary"]:hover {
        border-color: #d4d5d9;
        background: #e8e8eb;
        color: #111216;
    }
    .stButton > button p,
    .stDownloadButton > button p,
    .stLinkButton > a p {
        max-width: 100%;
        overflow: hidden;
        color: inherit !important;
        font-weight: inherit;
        overflow-wrap: normal;
        text-overflow: ellipsis;
        word-break: keep-all;
        white-space: nowrap;
    }
    .stLinkButton > a {
        min-width: 0;
        overflow: hidden;
    }
    [data-testid="stSidebar"] .stButton > button {
        justify-content: flex-start;
        border-color: transparent;
        background: transparent;
        color: #6e7179;
        box-shadow: none;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        border-color: transparent;
        background: #f0f0f2;
        color: #282a30;
    }
    [data-testid="stSidebar"] .stButton > button[kind="primary"] {
        border-color: transparent;
        background: #efeff1;
        color: #282a30;
        box-shadow: none;
    }
    [class*="st-key-edu_nav_"],
    [class*="st-key-lite_edu_nav_"] {
        margin-bottom: -0.3rem;
    }
    [class*="st-key-edu_nav_"] .stButton > button,
    [class*="st-key-lite_edu_nav_"] .stButton > button {
        min-height: 2rem;
        justify-content: flex-start;
        padding: 0.3rem 0.55rem;
        border: 0;
        border-radius: 6px;
        background: transparent;
        box-shadow: none;
        color: #333333;
    }
    [class*="st-key-edu_nav_"] .stButton > button:hover,
    [class*="st-key-lite_edu_nav_"] .stButton > button:hover {
        border: 0;
        background: #eeeeee;
        box-shadow: none;
    }
    [class*="st-key-edu_nav_"] .stButton > button[kind="primary"],
    [class*="st-key-lite_edu_nav_"] .stButton > button[kind="primary"] {
        border-left: 3px solid #111111;
        border-radius: 3px 6px 6px 3px;
        background: #e8e8e8;
        color: #000000;
        box-shadow: none;
    }
    [class*="st-key-edu_nav_"] .stButton > button p,
    [class*="st-key-lite_edu_nav_"] .stButton > button p {
        width: 100%;
        overflow: hidden;
        text-align: left;
        text-overflow: ellipsis;
        white-space: nowrap;
        font-size: 0.84rem;
        font-weight: 520;
    }
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea,
    [data-baseweb="select"] > div {
        border-color: #e0e1e4 !important;
        border-radius: 9px !important;
        background: #ffffff !important;
        box-shadow: none !important;
    }
    [data-testid="stTextInput"] input:focus,
    [data-testid="stTextArea"] textarea:focus {
        border-color: var(--pq-accent) !important;
        box-shadow: 0 0 0 3px rgba(80, 101, 245, 0.10) !important;
    }
    [class*="st-key-litescript_source_"] textarea {
        min-height: 32rem !important;
        padding: 1rem 1.05rem !important;
        border: 1px solid #dfe1e5 !important;
        border-radius: 11px !important;
        background: #fbfbfc !important;
        color: #17181b !important;
        font-family: "SFMono-Regular", Consolas, "Liberation Mono", monospace !important;
        font-size: 0.88rem !important;
        line-height: 1.55 !important;
        tab-size: 4;
        resize: vertical;
    }
    [data-testid="stExpander"] {
        border: 1px solid var(--pq-line);
        border-radius: 11px;
        background: #ffffff;
        overflow: hidden;
    }
    [data-testid="stExpander"] summary {
        font-weight: 650;
        color: #34363b;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.2rem;
        padding: 0.2rem;
        border-radius: 10px;
        background: #f2f2f4;
    }
    .stTabs [data-baseweb="tab"] {
        height: 2.35rem;
        padding: 0 0.9rem;
        border-radius: 8px;
        color: var(--pq-muted);
        font-weight: 650;
    }
    .stTabs [aria-selected="true"] {
        background: #ffffff;
        color: var(--pq-ink);
        box-shadow: 0 1px 2px rgba(25, 29, 45, 0.04);
    }
    [data-testid="stDialog"] > div {
        border-radius: 18px;
        border: 1px solid var(--pq-line);
        box-shadow: 0 24px 70px rgba(15, 23, 42, 0.18);
    }
    [data-testid="stDataFrame"],
    [data-testid="stPlotlyChart"] {
        border: 1px solid #e5e6e8;
        border-radius: 13px;
        overflow: hidden;
    }
    [data-testid="stAlert"] {
        border-radius: 12px;
        border-width: 1px;
    }
    .st-key-dsl_editor_clear_all button,
    .st-key-dsl_editor_select_all button,
    .st-key-litescript_editor_clear_all button,
    .st-key-litescript_editor_select_all button,
    .st-key-litescript_load_default button {
        width: auto !important;
        min-width: 5.4rem;
        min-height: 2rem;
        padding: 0.3rem 0.65rem !important;
        white-space: nowrap !important;
        line-height: 1 !important;
        font-size: 0.82rem !important;
    }
    .st-key-dsl_editor_clear_all button p,
    .st-key-dsl_editor_select_all button p,
    .st-key-litescript_editor_clear_all button p,
    .st-key-litescript_editor_select_all button p,
    .st-key-litescript_load_default button p {
        white-space: nowrap !important;
    }
    code, pre {
        border-radius: 10px !important;
    }
    .pq-lab-grid {
        display: grid;
        gap: 0.8rem;
    }
    .pq-free-start,
    .pq-upgrade-card {
        position: relative;
        overflow: hidden;
        padding: clamp(1.15rem, 2.4vw, 1.8rem);
        border: 1px solid #e2e4ea;
        border-radius: 18px;
        background:
            radial-gradient(circle at 94% 8%, rgba(153, 99, 233, 0.13), transparent 31%),
            radial-gradient(circle at 8% 92%, rgba(40, 191, 203, 0.11), transparent 34%),
            #ffffff;
        box-shadow: 0 16px 44px rgba(25, 29, 45, 0.07);
        margin: 0.2rem 0 1rem;
    }
    .pq-free-kicker,
    .pq-upgrade-kicker {
        color: #6a6e78;
        font-size: 0.72rem;
        font-weight: 750;
        letter-spacing: 0.1em;
    }
    .pq-free-title,
    .pq-upgrade-title {
        margin-top: 0.38rem;
        color: #101114;
        font-size: clamp(1.55rem, 3vw, 2.35rem);
        line-height: 1.06;
        font-weight: 760;
        letter-spacing: -0.035em;
    }
    .pq-free-copy,
    .pq-upgrade-copy {
        max-width: 43rem;
        margin-top: 0.65rem;
        color: #666a73;
        font-size: 0.98rem;
        line-height: 1.55;
    }
    .pq-free-steps {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.65rem;
        margin-top: 1.15rem;
    }
    .pq-free-steps > div {
        display: flex;
        gap: 0.65rem;
        align-items: flex-start;
        padding: 0.78rem;
        border: 1px solid rgba(225, 226, 231, 0.9);
        border-radius: 12px;
        background: rgba(248, 248, 250, 0.84);
        color: #555963;
        font-size: 0.86rem;
        line-height: 1.38;
    }
    .pq-free-steps b {
        display: grid;
        flex: 0 0 1.55rem;
        width: 1.55rem;
        height: 1.55rem;
        place-items: center;
        border-radius: 8px;
        color: #ffffff;
        background: linear-gradient(135deg, #5065f5, #9963e9);
        font-size: 0.75rem;
    }
    .pq-chat-working {
        display: flex;
        align-items: center;
        gap: 0.8rem;
        padding: 0.85rem 0.95rem;
        margin: 0.1rem 0 0.7rem;
        border: 1px solid #e2e4ea;
        border-radius: 12px;
        background: linear-gradient(135deg, rgba(80, 101, 245, 0.055), rgba(40, 191, 203, 0.045));
    }
    .pq-chat-working-pulse {
        width: 0.72rem;
        height: 0.72rem;
        flex: 0 0 0.72rem;
        border-radius: 50%;
        background: #5065f5;
        box-shadow: 0 0 0 0 rgba(80, 101, 245, 0.3);
        animation: pq-working-pulse 1.45s ease-out infinite;
    }
    .pq-chat-working strong {
        display: block;
        color: #202126;
        font-size: 0.9rem;
        letter-spacing: -0.01em;
    }
    .pq-chat-working span {
        display: block;
        margin-top: 0.15rem;
        color: #777a82;
        font-size: 0.76rem;
        line-height: 1.35;
    }
    @keyframes pq-working-pulse {
        0% { box-shadow: 0 0 0 0 rgba(80, 101, 245, 0.30); }
        70% { box-shadow: 0 0 0 0.55rem rgba(80, 101, 245, 0); }
        100% { box-shadow: 0 0 0 0 rgba(80, 101, 245, 0); }
    }
    .pq-upgrade-benefits {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 1rem;
    }
    .pq-upgrade-benefits span {
        padding: 0.38rem 0.62rem;
        border: 1px solid #e0e2e7;
        border-radius: 999px;
        color: #454952;
        background: rgba(255, 255, 255, 0.82);
        font-size: 0.78rem;
        font-weight: 650;
    }
    .pq-upgrade-note {
        margin-top: 0.82rem;
        color: #858892;
        font-size: 0.76rem;
    }
    @media (max-width: 720px) {
        .pq-free-steps {
            grid-template-columns: 1fr;
        }
    }
    .st-key-workspace_mode_switch_shell {
        position: fixed;
        top: 0.55rem;
        left: 50%;
        z-index: 1000001;
        width: fit-content;
        max-width: calc(100vw - 2rem);
        padding: 0;
        margin: 0;
        border: 0;
        background: transparent;
        box-shadow: none;
        transform: translateX(-50%);
    }
    .st-key-workspace_mode_switch_shell [data-testid="stSegmentedControl"] {
        margin: 0;
        max-width: calc(100vw - 2rem);
        padding: 0.25rem 0.3rem;
        border: 1px solid #e1e2e5;
        border-radius: 12px;
        background: rgba(255, 255, 255, 0.97);
        backdrop-filter: blur(18px);
        box-shadow: 0 8px 30px rgba(25, 29, 45, 0.07);
        overflow-x: auto;
        scrollbar-width: none;
    }
    .st-key-workspace_mode_switch_shell [data-testid="stSegmentedControl"]::-webkit-scrollbar {
        display: none;
    }
    .st-key-workspace_mode_switch_shell [data-testid="stSegmentedControl"] button {
        flex: 0 0 auto;
        min-width: max-content;
        min-height: 2.25rem;
        border: 0;
        border-radius: 8px;
        color: #747780;
        background: transparent;
        box-shadow: none;
        font-size: 0.78rem;
        font-weight: 620;
        white-space: nowrap;
    }
    .st-key-workspace_mode_switch_shell [data-testid="stSegmentedControl"] button p {
        white-space: nowrap;
    }
    .st-key-workspace_mode_switch_shell [data-testid="stSegmentedControl"] button[aria-pressed="true"] {
        color: #16171a;
        background: #efeff1;
    }
    [data-testid="stDialog"] .stLinkButton > a,
    [data-testid="stDialog"] .stButton > button {
        width: 100%;
        min-width: 0;
    }
    .st-key-chart_suite_back {
        position: fixed;
        top: 0.72rem;
        left: 1rem;
        z-index: 1000002;
        width: auto;
        margin: 0;
    }
    .st-key-chart_suite_back button {
        width: auto !important;
        min-height: 2.15rem;
        padding: 0.35rem 0.8rem !important;
        border-color: #cbd5e1 !important;
        background: rgba(255, 255, 255, 0.96) !important;
        color: #24384c !important;
        box-shadow: 0 5px 16px rgba(15, 23, 42, 0.08) !important;
        white-space: nowrap;
    }
    .st-key-chart_suite_page {
        position: relative;
        left: 50%;
        width: min(112rem, calc(100vw - 2rem));
        margin-top: -1.05rem;
        transform: translateX(-50%);
    }
    .st-key-chart_suite_page iframe {
        display: block;
        border: 0;
    }
    .st-key-nl_chat_model_bar {
        position: fixed;
        top: 4.15rem;
        left: 50%;
        z-index: 1000000;
        width: min(28rem, calc(100vw - 2rem));
        margin: 0;
        padding: 0.2rem 0;
        background: transparent;
        transform: translateX(-50%);
        pointer-events: none;
    }
    .st-key-nl_chat_model_bar [data-testid="stPopover"] {
        pointer-events: auto;
    }
    .st-key-nl_chat_model_bar [data-testid="stPopover"] > button {
        min-height: 2.2rem;
        border: 1px solid #e0e1e4;
        border-radius: 9px;
        background: rgba(255, 255, 255, 0.97);
        color: #34363b;
        box-shadow: 0 3px 12px rgba(25, 29, 45, 0.045);
    }
    [class*="st-key-nl_chat_history_"],
    [class*="st-key-research_chat_history_"] {
        width: min(100%, 76rem);
        margin: 0 auto;
        padding: 2.65rem 0.25rem 6.25rem;
    }
    [class*="st-key-nl_chat_history_"] [data-testid="stChatMessage"],
    [class*="st-key-research_chat_history_"] [data-testid="stChatMessage"] {
        margin-bottom: 0.65rem;
        padding-left: clamp(0rem, 1.2vw, 0.75rem);
        padding-right: clamp(0rem, 1.2vw, 0.75rem);
        border: 1px solid #e7e7ea;
        border-radius: 13px;
        background: #ffffff;
    }
    [class*="st-key-nl_chat_history_"] [data-testid="stChatMessage"][aria-label*="user" i],
    [class*="st-key-research_chat_history_"] [data-testid="stChatMessage"][aria-label*="user" i] {
        border-color: #23252a;
        background: #23252a;
        color: #ffffff;
    }
    [class*="st-key-nl_chat_history_"] [data-testid="stChatMessage"][aria-label*="user" i] p,
    [class*="st-key-research_chat_history_"] [data-testid="stChatMessage"][aria-label*="user" i] p {
        color: #ffffff;
    }
    [data-testid="stChatInput"] {
        width: min(100%, 76rem);
        margin-right: auto;
        margin-left: auto;
    }
    [data-testid="stChatInput"] > div {
        border-color: #dedfe3;
        border-radius: 12px;
        background: #ffffff;
        box-shadow: 0 10px 30px rgba(25, 29, 45, 0.08);
    }
    @media (max-width: 900px) {
        [data-testid="stAppViewContainer"] > .main .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
            padding-top: 4.2rem;
            padding-bottom: 1rem;
        }
        .st-key-workspace_mode_switch_shell {
            top: 0.45rem;
            width: calc(100vw - 1rem);
            max-width: none;
        }
        .st-key-workspace_mode_switch_shell [data-testid="stSegmentedControl"] {
            overflow-x: auto;
            scrollbar-width: none;
        }
        .st-key-workspace_mode_switch_shell [data-testid="stSegmentedControl"]::-webkit-scrollbar {
            display: none;
        }
        .st-key-workspace_mode_switch_shell [data-testid="stSegmentedControl"] button {
            min-width: max-content;
            padding-right: 0.45rem;
            padding-left: 0.45rem;
            font-size: 0.7rem;
        }
        .st-key-chart_suite_back {
            top: 4.05rem;
            left: 1rem;
        }
        .st-key-chart_suite_page {
            width: calc(100vw - 1rem);
            margin-top: 2.25rem;
        }
        .st-key-nl_chat_model_bar {
            top: 4rem;
            width: min(26rem, calc(100vw - 1rem));
        }
        [class*="st-key-nl_chat_history_"],
        [class*="st-key-research_chat_history_"] {
            padding: 2.4rem 0 5.5rem;
        }
    }
    [data-stale="true"],
    [data-testid="stElementContainer"][data-stale="true"] {
        opacity: 1 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def pretty_json(value: dict) -> str:
    return json.dumps(value, indent=2)


def load_backtester_module():
    import price_action_features
    import backtester_v5

    # Feature registries and the engine module are shared by all sessions in a
    # Cloud Run process. Reloading them during a request can expose another
    # session to a partially reloaded module. Deployments are immutable, so a
    # normal import is both sufficient and concurrency-safe.
    _ = price_action_features
    return backtester_v5


@st.cache_resource
def get_live_manager():
    return coinbase_ws_engine.CoinbaseMultiStrategyManager()


def get_ace_editor():
    try:
        module = importlib.import_module("streamlit_ace")
    except ModuleNotFoundError:
        return None
    return getattr(module, "st_ace", None)


def ensure_editor_state():
    if "strategy_json_text" not in st.session_state:
        text = pretty_json(DEFAULT_STRATEGY)
        st.session_state.strategy_json_text = text
    if "strategy_json_version" not in st.session_state:
        st.session_state.strategy_json_version = 0
    if "user_prompt_text" not in st.session_state:
        st.session_state.user_prompt_text = DEFAULT_PROMPT
        st.session_state.user_prompt_editor = DEFAULT_PROMPT
        st.session_state.user_prompt_fallback = DEFAULT_PROMPT
    if "retry_feedback_text" not in st.session_state:
        st.session_state.retry_feedback_text = ""
        st.session_state.retry_feedback_editor = ""
        st.session_state.retry_feedback_fallback = ""
    if "selected_template" not in st.session_state:
        st.session_state.selected_template = DEFAULT_TEMPLATE_NAME
    if "selected_editor_theme" not in st.session_state:
        st.session_state.selected_editor_theme = DEFAULT_EDITOR_THEME
    if "selected_litescript_editor_theme" not in st.session_state:
        st.session_state.selected_litescript_editor_theme = DEFAULT_EDITOR_THEME
    if "selected_prompt_theme" not in st.session_state:
        st.session_state.selected_prompt_theme = DEFAULT_EDITOR_THEME
    if "selected_llm_model" not in st.session_state:
        st.session_state.selected_llm_model = DEFAULT_LLM_MODEL
    if "selected_reasoning_effort" not in st.session_state:
        st.session_state.selected_reasoning_effort = DEFAULT_REASONING_EFFORT
    if "strategy_capability_mode" not in st.session_state:
        st.session_state.strategy_capability_mode = (
            CAPABILITY_ADVANCED
            if bool(st.session_state.get("advanced_features_enabled", False))
            else CAPABILITY_NORMAL
        )
    if "calibration_enabled" not in st.session_state:
        st.session_state.calibration_enabled = True
    if "calibration_percent" not in st.session_state:
        st.session_state.calibration_percent = DEFAULT_CALIBRATION_PERCENT
    if "test_window_percent" not in st.session_state:
        st.session_state.test_window_percent = DEFAULT_TEST_WINDOW
    if "live_product_id" not in st.session_state:
        st.session_state.live_product_id = DEFAULT_LIVE_PRODUCT_ID
    if "live_interval" not in st.session_state:
        st.session_state.live_interval = DEFAULT_LIVE_INTERVAL
    if "live_refresh_seconds" not in st.session_state:
        st.session_state.live_refresh_seconds = DEFAULT_LIVE_REFRESH_SECONDS
    if "live_candle_limit" not in st.session_state:
        st.session_state.live_candle_limit = DEFAULT_LIVE_CANDLE_LIMIT
    if "live_order_book_depth" not in st.session_state:
        st.session_state.live_order_book_depth = DEFAULT_LIVE_ORDER_BOOK_DEPTH
    if "live_auto_refresh" not in st.session_state:
        st.session_state.live_auto_refresh = True
    if "pending_live_deployments" not in st.session_state:
        st.session_state.pending_live_deployments = []
    if "last_live_deployments" not in st.session_state:
        st.session_state.last_live_deployments = []
    if "last_backtest_state" not in st.session_state:
        st.session_state.last_backtest_state = None
    if "strategy_library" not in st.session_state:
        st.session_state.strategy_library = {}
    if "portfolio_state_version" not in st.session_state:
        st.session_state.portfolio_state_version = 0
    if "portfolios" not in st.session_state:
        st.session_state.portfolios = [
            {"id": f"portfolio_{idx + 1}", "name": name, "strategy_ids": []}
            for idx, name in enumerate(DEFAULT_PORTFOLIO_NAMES)
        ]
    if "dsl_copilot_messages" not in st.session_state:
        st.session_state.dsl_copilot_messages = []
    if "dsl_copilot_input_version" not in st.session_state:
        st.session_state.dsl_copilot_input_version = 0
    if "dsl_projects" not in st.session_state:
        project_id = f"dsl_{int(time.time() * 1000)}"
        st.session_state.dsl_projects = [
            {
                "id": project_id,
                "title": "First strategy",
                "code": st.session_state.strategy_json_text,
                "copilot_messages": [],
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        ]
        st.session_state.active_dsl_project_id = project_id
    if "active_dsl_project_id" not in st.session_state:
        projects = st.session_state.get("dsl_projects", [])
        st.session_state.active_dsl_project_id = projects[0]["id"] if projects else ""
    if "litescript_text" not in st.session_state:
        st.session_state.litescript_text = DEFAULT_LITESCRIPT
    if "litescript_version" not in st.session_state:
        st.session_state.litescript_version = 0
    if "litescript_compiled_strategy" not in st.session_state:
        st.session_state.litescript_compiled_strategy = None
    existing_litescript_projects = st.session_state.get("litescript_projects")
    if (
        not isinstance(existing_litescript_projects, list)
        or not existing_litescript_projects
    ):
        project_id = f"lite_{int(time.time() * 1000)}"
        st.session_state.litescript_projects = [
            {
                "id": project_id,
                "title": "First LiteScript",
                "code": st.session_state.litescript_text,
                "compiled_strategy": None,
                "created_at": datetime.now(timezone.utc).isoformat(
                    timespec="seconds"
                ),
            }
        ]
        st.session_state.active_litescript_project_id = project_id
    projects = st.session_state.get("litescript_projects", [])
    active_litescript_project_id = st.session_state.get(
        "active_litescript_project_id", ""
    )
    if active_litescript_project_id not in {
        str(project.get("id", "")) for project in projects
        if isinstance(project, dict)
    }:
        st.session_state.active_litescript_project_id = (
            projects[0]["id"] if projects else ""
        )
    if "strategy_iteration_memory" not in st.session_state:
        st.session_state.strategy_iteration_memory = []
    if "nl_chats" not in st.session_state:
        chat_id = f"chat_{int(time.time() * 1000)}"
        st.session_state.nl_chats = [
            {
                "id": chat_id,
                "title": "New strategy chat",
                "messages": [],
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        ]
        st.session_state.active_nl_chat_id = chat_id
    if "active_nl_chat_id" not in st.session_state:
        chats = st.session_state.get("nl_chats", [])
        st.session_state.active_nl_chat_id = chats[0]["id"] if chats else ""
    if "pending_nl_chat_message" not in st.session_state:
        st.session_state.pending_nl_chat_message = ""
    if "pending_saved_backtest_restore" not in st.session_state:
        st.session_state.pending_saved_backtest_restore = None
    if "lite_nl_chats" not in st.session_state:
        lite_chat_id = f"lite_nl_{int(time.time() * 1000)}"
        st.session_state.lite_nl_chats = [
            {
                "id": lite_chat_id,
                "title": "New Lite NL chat",
                "messages": [],
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        ]
        st.session_state.active_lite_nl_chat_id = lite_chat_id
    if "active_lite_nl_chat_id" not in st.session_state:
        lite_chats = st.session_state.get("lite_nl_chats", [])
        st.session_state.active_lite_nl_chat_id = (
            lite_chats[0]["id"] if lite_chats else ""
        )
    if "pending_lite_nl_message" not in st.session_state:
        st.session_state.pending_lite_nl_message = ""
    if "pending_lite_nl_restore" not in st.session_state:
        st.session_state.pending_lite_nl_restore = None
    if "research_chats" not in st.session_state:
        research_id = f"research_{int(time.time() * 1000)}"
        st.session_state.research_chats = [
            {
                "id": research_id,
                "title": "New research question",
                "messages": [],
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        ]
        st.session_state.active_research_chat_id = research_id
    if "active_research_chat_id" not in st.session_state:
        research_chats = st.session_state.get("research_chats", [])
        st.session_state.active_research_chat_id = (
            research_chats[0]["id"] if research_chats else ""
        )
    if "pending_research_message" not in st.session_state:
        st.session_state.pending_research_message = ""
    if "workspace_mode" not in st.session_state:
        st.session_state.workspace_mode = "LiteScript"
    if "education_completed_ids" not in st.session_state:
        st.session_state.education_completed_ids = []
    if "education_chapter_id" not in st.session_state:
        st.session_state.education_chapter_id = "welcome_trader"
    if "litescript_education_completed_ids" not in st.session_state:
        st.session_state.litescript_education_completed_ids = []
    if "litescript_education_chapter_id" not in st.session_state:
        st.session_state.litescript_education_chapter_id = "home"


def load_template_into_state(template_name: str):
    text = pretty_json(STRATEGY_TEMPLATES[template_name])
    replace_strategy_editor_text(text)


def replace_strategy_editor_text(text: str):
    normalized_text = str(text).strip()
    if normalized_text:
        normalized_text = pretty_json(json.loads(normalized_text))
    st.session_state.strategy_json_text = normalized_text
    st.session_state.strategy_json_version += 1
    active_project = _active_dsl_project()
    if active_project is not None:
        active_project["code"] = normalized_text


def apply_dsl_replacements(current_code: str, replacements: list[dict]) -> str:
    updated = str(current_code)
    for index, replacement in enumerate(replacements, start=1):
        old_code = str(replacement.get("old_code", ""))
        new_code = str(replacement.get("new_code", ""))
        occurrences = updated.count(old_code)
        if occurrences != 1:
            raise ValueError(
                f"Change {index} expected one exact match but found {occurrences}. "
                "The project may have changed since this patch was proposed."
            )
        updated = updated.replace(old_code, new_code, 1)
    normalized = json.loads(updated)
    return json.dumps(normalized, indent=2)


def _dsl_projects() -> list[dict]:
    projects = st.session_state.get("dsl_projects", [])
    return projects if isinstance(projects, list) else []


def _active_dsl_project() -> dict | None:
    active_id = st.session_state.get("active_dsl_project_id", "")
    return next((project for project in _dsl_projects() if project.get("id") == active_id), None)


def _save_active_dsl_project() -> None:
    project = _active_dsl_project()
    if project is None:
        return
    project["code"] = st.session_state.get("strategy_json_text", "")
    project["copilot_messages"] = list(st.session_state.get("dsl_copilot_messages", []))


def create_dsl_project() -> None:
    _save_active_dsl_project()
    project_id = f"dsl_{int(time.time() * 1000)}"
    project_number = len(_dsl_projects()) + 1
    project = {
        "id": project_id,
        "title": f"Strategy {project_number}",
        "code": pretty_json(DEFAULT_STRATEGY),
        "copilot_messages": [],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    st.session_state.dsl_projects.append(project)
    st.session_state.active_dsl_project_id = project_id
    st.session_state.dsl_copilot_messages = []
    st.session_state.dsl_copilot_input_version += 1
    st.session_state.strategy_json_text = project["code"]
    st.session_state.strategy_json_version += 1


def select_dsl_project(project_id: str) -> None:
    _save_active_dsl_project()
    project = next((item for item in _dsl_projects() if item.get("id") == project_id), None)
    if project is None:
        return
    st.session_state.active_dsl_project_id = project_id
    st.session_state.strategy_json_text = str(project.get("code", ""))
    st.session_state.dsl_copilot_messages = list(project.get("copilot_messages", []))
    st.session_state.dsl_copilot_input_version += 1
    st.session_state.strategy_json_version += 1


def clear_dsl_copilot_state():
    st.session_state.dsl_copilot_messages = []
    st.session_state.dsl_copilot_input_version += 1
    project = _active_dsl_project()
    if project is not None:
        project["copilot_messages"] = []


def _litescript_projects() -> list[dict]:
    projects = st.session_state.get("litescript_projects", [])
    return projects if isinstance(projects, list) else []


def _active_litescript_project() -> dict | None:
    active_id = st.session_state.get("active_litescript_project_id", "")
    return next(
        (
            project
            for project in _litescript_projects()
            if project.get("id") == active_id
        ),
        None,
    )


def _save_active_litescript_project() -> None:
    project = _active_litescript_project()
    if project is None:
        return
    project["code"] = str(st.session_state.get("litescript_text", ""))
    project["compiled_strategy"] = copy.deepcopy(
        st.session_state.get("litescript_compiled_strategy")
    )


def replace_litescript_editor_text(text: str) -> None:
    st.session_state.litescript_text = str(text).strip()
    st.session_state.litescript_version += 1
    st.session_state.litescript_compiled_strategy = None
    _save_active_litescript_project()


def create_litescript_project() -> None:
    _save_active_litescript_project()
    project_id = f"lite_{int(time.time() * 1000)}"
    project_number = len(_litescript_projects()) + 1
    project = {
        "id": project_id,
        "title": f"LiteScript {project_number}",
        "code": DEFAULT_LITESCRIPT,
        "compiled_strategy": None,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    st.session_state.litescript_projects.append(project)
    st.session_state.active_litescript_project_id = project_id
    st.session_state.litescript_text = project["code"]
    st.session_state.litescript_compiled_strategy = None
    st.session_state.litescript_version += 1


def select_litescript_project(project_id: str) -> None:
    _save_active_litescript_project()
    project = next(
        (
            item
            for item in _litescript_projects()
            if item.get("id") == project_id
        ),
        None,
    )
    if project is None:
        return
    st.session_state.active_litescript_project_id = project_id
    st.session_state.litescript_text = str(project.get("code", ""))
    st.session_state.litescript_compiled_strategy = copy.deepcopy(
        project.get("compiled_strategy")
    )
    st.session_state.litescript_version += 1


def _strategy_memory_items() -> list[dict]:
    items = st.session_state.get("strategy_iteration_memory", [])
    return items if isinstance(items, list) else []


def clear_strategy_iteration_memory():
    st.session_state.strategy_iteration_memory = []


@st.cache_data(show_spinner=False)
def _read_icon_bytes(path_text: str, modified_ns: int) -> bytes:
    """Load a versioned icon payload instead of exposing a container-local path."""

    del modified_ns  # Included in the cache key so replaced assets reload cleanly.
    return Path(path_text).read_bytes()


def _icon_bytes(path: Path) -> bytes | None:
    try:
        stat = path.stat()
        return _read_icon_bytes(str(path), stat.st_mtime_ns)
    except (OSError, ValueError):
        return None


def ai_chat_avatar() -> bytes | str:
    return _icon_bytes(AI_ICON_PATH) or ":material/auto_awesome:"


def user_chat_avatar() -> bytes | str:
    return _icon_bytes(USER_ICON_PATH) or ":material/person:"


def _nl_chats() -> list[dict]:
    chats = st.session_state.get("nl_chats", [])
    return chats if isinstance(chats, list) else []


def _active_nl_chat() -> dict:
    chats = _nl_chats()
    active_id = st.session_state.get("active_nl_chat_id", "")
    for chat in chats:
        if chat.get("id") == active_id:
            _repair_chat_turn_sequence(chat)
            return chat
    if chats:
        st.session_state.active_nl_chat_id = chats[0].get("id", "")
        _repair_chat_turn_sequence(chats[0])
        return chats[0]
    chat_id = f"chat_{int(time.time() * 1000)}"
    chat = {
        "id": chat_id,
        "title": "New strategy chat",
        "messages": [],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    st.session_state.nl_chats = [chat]
    st.session_state.active_nl_chat_id = chat_id
    return chat


def _repair_chat_turn_sequence(chat: dict):
    """Backfill a neutral assistant turn where an older failed run stored no response."""
    messages = chat.get("messages", [])
    if not isinstance(messages, list) or not messages:
        return

    repaired = []
    changed = False
    for message in messages:
        if not isinstance(message, dict):
            message = {
                "role": "user",
                "content": str(message or "").strip(),
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            changed = True
        role = str(message.get("role", "user"))
        if role == "user" and repaired and repaired[-1].get("role") == "user":
            repaired.append(
                {
                    "role": "assistant",
                    "content": (
                        "That attempt ended before a valid backtest response was created. "
                        "The following message continued the correction."
                    ),
                    "created_at": message.get(
                        "created_at",
                        datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    ),
                }
            )
            changed = True
        repaired.append(message)
    request_is_running = bool(st.session_state.get("pending_nl_chat_message"))
    if repaired and repaired[-1].get("role") == "user" and not request_is_running:
        repaired.append(
            {
                "role": "assistant",
                "content": (
                    "This test was interrupted before PocketQuant could produce a result. "
                    "Nothing was silently accepted: please send the request again to retry it."
                ),
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        )
        chat.pop("active_request", None)
        changed = True
    if changed:
        chat["messages"] = repaired


def _nl_chat_has_content(chat: dict) -> bool:
    if not isinstance(chat, dict):
        return False
    if chat.get("messages"):
        return True
    return chat.get("last_backtest_state") is not None


def create_nl_chat():
    current_chat = _active_nl_chat()
    if not _nl_chat_has_content(current_chat):
        st.session_state.last_backtest_state = None
        st.rerun()

    chat_id = f"chat_{int(time.time() * 1000)}"
    chat = {
        "id": chat_id,
        "title": "New strategy chat",
        "messages": [],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    st.session_state.nl_chats = [chat] + _nl_chats()
    st.session_state.active_nl_chat_id = chat_id
    st.session_state.last_backtest_state = None
    st.rerun()


def append_nl_chat_message(
    role: str,
    content: str,
    strategy_payload: dict | None = None,
    backtest_state: dict | None = None,
):
    chat = _active_nl_chat()
    message = {
        "role": str(role),
        "content": str(content or "").strip(),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if isinstance(strategy_payload, dict):
        message["strategy_json"] = copy.deepcopy(strategy_payload)
    if isinstance(backtest_state, dict):
        message["backtest_state"] = copy.deepcopy(backtest_state)
    chat.setdefault("messages", []).append(message)
    if role == "user" and (chat.get("title") == "New strategy chat" or not chat.get("title")):
        title = str(content or "").strip().replace("\n", " ")
        chat["title"] = title[:42] + ("..." if len(title) > 42 else "")


def _lite_nl_chats() -> list[dict]:
    chats = st.session_state.get("lite_nl_chats", [])
    return chats if isinstance(chats, list) else []


def _active_lite_nl_chat() -> dict:
    active_id = st.session_state.get("active_lite_nl_chat_id", "")
    for chat in _lite_nl_chats():
        if chat.get("id") == active_id:
            return chat
    if _lite_nl_chats():
        chat = _lite_nl_chats()[0]
        st.session_state.active_lite_nl_chat_id = chat.get("id", "")
        return chat
    chat_id = f"lite_nl_{int(time.time() * 1000)}"
    chat = {
        "id": chat_id,
        "title": "New Lite NL chat",
        "messages": [],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    st.session_state.lite_nl_chats = [chat]
    st.session_state.active_lite_nl_chat_id = chat_id
    return chat


def create_lite_nl_chat() -> None:
    current = _active_lite_nl_chat()
    if not current.get("messages"):
        st.session_state.last_backtest_state = None
        return
    chat_id = f"lite_nl_{int(time.time() * 1000)}"
    chat = {
        "id": chat_id,
        "title": "New Lite NL chat",
        "messages": [],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    st.session_state.lite_nl_chats = [chat] + _lite_nl_chats()
    st.session_state.active_lite_nl_chat_id = chat_id
    st.session_state.pending_lite_nl_message = ""
    st.session_state.pending_lite_nl_restore = None
    st.session_state.last_backtest_state = None


def append_lite_nl_message(
    role: str,
    content: str,
    *,
    litescript: str | None = None,
    strategy_payload: dict | None = None,
    backtest_state: dict | None = None,
) -> None:
    chat = _active_lite_nl_chat()
    message = {
        "role": str(role),
        "content": str(content or "").strip(),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if str(litescript or "").strip():
        message["litescript"] = str(litescript).strip()
    if isinstance(strategy_payload, dict):
        message["strategy_json"] = copy.deepcopy(strategy_payload)
    if isinstance(backtest_state, dict):
        message["backtest_state"] = copy.deepcopy(backtest_state)
    chat.setdefault("messages", []).append(message)
    if role == "user" and chat.get("title") in {None, "", "New Lite NL chat"}:
        title = str(content or "").strip().replace("\n", " ")
        chat["title"] = title[:42] + ("..." if len(title) > 42 else "")


def build_lite_nl_chat_prompt(current_message: str) -> str:
    lines = [
        "Continue this PocketQuant Lite NL strategy conversation.",
        "Preserve prior rules unless the newest request changes them.",
        "Return one complete revised LiteScript program for the newest request.",
        "",
        "Conversation:",
    ]
    for index, message in enumerate(_active_lite_nl_chat().get("messages", []), start=1):
        content = str(message.get("content", "")).strip()
        if content:
            lines.append(f"{index}. {str(message.get('role', 'user')).title()}: {content}")
        source = str(message.get("litescript", "")).strip()
        if source:
            lines.extend(["Previous complete LiteScript:", source])
    lines.extend(["", "Newest user request:", str(current_message).strip()])
    return "\n".join(lines).strip()


def _queue_lite_nl_prompt(prompt: str) -> None:
    cleaned = str(prompt or "").strip()
    if not cleaned:
        return
    append_lite_nl_message("user", cleaned)
    st.session_state.pending_lite_nl_message = cleaned
    _autosave_cloud_workspace()


def _research_chats() -> list[dict]:
    chats = st.session_state.get("research_chats", [])
    return chats if isinstance(chats, list) else []


def _active_research_chat() -> dict:
    active_id = st.session_state.get("active_research_chat_id", "")
    for chat in _research_chats():
        if chat.get("id") == active_id:
            return chat
    if _research_chats():
        chat = _research_chats()[0]
        st.session_state.active_research_chat_id = chat["id"]
        return chat
    research_id = f"research_{int(time.time() * 1000)}"
    chat = {
        "id": research_id,
        "title": "New research question",
        "messages": [],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    st.session_state.research_chats = [chat]
    st.session_state.active_research_chat_id = research_id
    return chat


def create_research_chat() -> None:
    current = _active_research_chat()
    if not current.get("messages"):
        return
    research_id = f"research_{int(time.time() * 1000)}"
    chat = {
        "id": research_id,
        "title": "New research question",
        "messages": [],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    st.session_state.research_chats = [chat] + _research_chats()
    st.session_state.active_research_chat_id = research_id


def append_research_message(role: str, content: str, **extra) -> None:
    chat = _active_research_chat()
    message = {
        "role": str(role),
        "content": str(content or "").strip(),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **extra,
    }
    chat.setdefault("messages", []).append(message)
    if role == "user" and chat.get("title") == "New research question":
        title = str(content).strip().replace("\n", " ")
        chat["title"] = title[:46] + ("..." if len(title) > 46 else "")


def classify_strategy_failure(error) -> dict:
    detail = str(error or "Unknown error").strip()
    lowered = detail.lower()

    categories = [
        (
            (
                "portfolio dsl validation",
                "portfolio market",
                "portfolio book",
                "order group",
                "order rule",
                "portfolio state",
                "state condition",
            ),
            "Portfolio DSL",
            "A market, book, state feature, order group, or cross-asset order rule is inconsistent.",
            (
                "Check that every book references a declared market, every market has a close "
                "`price_col`, state features are defined before use, and signal clauses reference "
                "existing comparison classes."
            ),
        ),
        (
            ("undefined class", "missing class boolean", "comparison ids are not class ids"),
            "DSL class reference",
            "An action references a class that is not defined by any comparison.",
            "Use the values from `comparisons.class` in entry, pause, and exit clauses—not comparison IDs.",
        ),
        (
            ("json", "expecting ',' delimiter", "unterminated string", "decode"),
            "JSON syntax",
            "The generated payload is not valid JSON.",
            "Check commas, quotation marks, brackets, and ensure the response contains one complete JSON object.",
        ),
        (
            ("no data fetched", "possibly delisted", "no timezone found", "no price data", "no data"),
            "Asset or market data",
            "The requested asset/interval could not be resolved to usable market data.",
            "Check the ticker format and data-source support, for example `BTC-USD` for Yahoo or `BTC-USD` for Coinbase.",
        ),
        (
            ("no interval/asset", "could not find a primary close", "execution_price_col", "missing ohlc"),
            "Execution market",
            "PocketQuant could not determine or load the market that should receive the trades.",
            "Set `execution_price_col` explicitly and make sure it matches a referenced market field.",
        ),
        (
            ("missing required column", "base column", "unsupported atomic token", "invalid atomic token", "field_a", "field_b"),
            "DSL field syntax",
            "A field or indicator expression does not compile to an available dataframe column.",
            "Check `(interval_asset_field)` ordering, indicator lookbacks, suffixes, and supported reducers.",
        ),
        (
            ("illegal action clause", "unsupported operator", "invalid shift", "shift range", "reducer"),
            "DSL action syntax",
            "An operator, historical range, reducer, or action clause is outside the DSL grammar.",
            "Use supported operators and ensure every historical range collapses to one value.",
        ),
        (
            ("risk_management", "stop_loss", "take_profit", "trailing", "drawdown"),
            "Risk configuration",
            "A risk-management value is missing, malformed, or outside its allowed range.",
            "Use positive percentage numbers and the documented trailing-profit object.",
        ),
        (
            ("openai", "api key", "rate limit", "timed out", "timeout", "connection"),
            "Model or network",
            "The model request or an external service failed before a valid strategy was produced.",
            "Check credentials and connectivity, then retry. A timeout does not indicate a strategy error.",
        ),
    ]
    for needles, category, summary, suggestion in categories:
        if any(needle in lowered for needle in needles):
            return {
                "category": category,
                "summary": summary,
                "suggestion": suggestion,
                "detail": detail,
            }

    return {
        "category": "Backtest runtime",
        "summary": "The strategy passed initial generation but failed during compilation or execution.",
        "suggestion": "Open the technical detail, identify the failing stage, and simplify the strategy before retrying.",
        "detail": detail,
    }


def build_strategy_failure_message(errors: list) -> str:
    diagnostics = [classify_strategy_failure(error) for error in errors if str(error or "").strip()]
    if not diagnostics:
        diagnostics = [classify_strategy_failure("Unknown strategy failure.")]

    lines = ["The strategy could not be backtested.", "", "Troubleshooting:"]
    seen = set()
    for diagnostic in diagnostics:
        signature = (diagnostic["category"], diagnostic["detail"])
        if signature in seen:
            continue
        seen.add(signature)
        lines.extend(
            [
                f"- **{diagnostic['category']}** — {diagnostic['summary']}",
                f"  - What to check: {diagnostic['suggestion']}",
                f"  - Technical detail: `{diagnostic['detail']}`",
            ]
        )
    return "\n".join(lines)


def build_nl_chat_prompt(current_message: str) -> str:
    chat = _active_nl_chat()
    lines = [
        "You are continuing a PocketQuant natural-language strategy chat.",
        "Use the full chat history below, including previous prompts and generated strategy JSON, to preserve refinements.",
        "Return one corrected full executable strategy JSON for the newest user request.",
        "",
        "Chat history:",
    ]
    for idx, message in enumerate(chat.get("messages", []), start=1):
        role = str(message.get("role", "user")).title()
        content = str(message.get("content", "")).strip()
        if content:
            lines.append(f"\n{idx}. {role}: {content}")
        strategy_json = message.get("strategy_json")
        if isinstance(strategy_json, dict):
            lines.append("Strategy JSON:")
            lines.append(json.dumps(strategy_json, ensure_ascii=False, separators=(",", ":")))
    lines.append(f"\nNewest user request:\n{str(current_message).strip()}")
    return "\n".join(lines).strip()


def remember_strategy_iteration(
    *,
    action: str,
    base_prompt: str,
    improvement_request: str,
    strategy_payload: dict,
    metrics: dict | None = None,
):
    if not isinstance(strategy_payload, dict):
        return

    memory = _strategy_memory_items()
    item = {
        "action": str(action or "").strip(),
        "base_prompt": str(base_prompt or "").strip(),
        "improvement_request": str(improvement_request or "").strip(),
        "strategy": copy.deepcopy(strategy_payload),
        "metrics": copy.deepcopy(metrics or {}),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    memory.append(item)
    st.session_state.strategy_iteration_memory = memory[-MAX_STRATEGY_ITERATION_MEMORY:]


def build_strategy_memory_context(memory: list[dict] | None = None) -> str:
    memory = list(memory if memory is not None else _strategy_memory_items())
    if not memory:
        return ""

    lines = [
        "Recent strategy iteration memory:",
        "Use this memory to preserve prior corrections and avoid repeating rejected interpretations.",
        "Newest items are last.",
    ]
    for idx, item in enumerate(memory[-MAX_STRATEGY_ITERATION_MEMORY:], start=1):
        strategy = item.get("strategy", {})
        metrics = item.get("metrics", {}) if isinstance(item.get("metrics", {}), dict) else {}
        lines.append(f"\nIteration {idx}:")
        if item.get("action"):
            lines.append(f"Action: {item['action']}")
        if item.get("improvement_request"):
            lines.append(f"Improvement request: {item['improvement_request']}")
        elif item.get("base_prompt"):
            lines.append(f"Request: {item['base_prompt']}")
        if metrics:
            metric_bits = []
            if metrics.get("total_return_pct") is not None:
                metric_bits.append(f"return={float(metrics['total_return_pct']):.2f}%")
            if metrics.get("max_drawdown_pct") is not None:
                metric_bits.append(f"max_drawdown={float(metrics['max_drawdown_pct']):.2f}%")
            if metrics.get("total_trades") is not None:
                metric_bits.append(f"trades={int(metrics['total_trades'])}")
            if metric_bits:
                lines.append("Backtest metrics: " + ", ".join(metric_bits))
        lines.append(
            "Strategy JSON: "
            + json.dumps(strategy, ensure_ascii=False, separators=(",", ":"))
        )

    return "\n".join(lines).strip()


def build_retry_prompt(base_prompt: str, feedback: str, memory: list[dict] | None = None) -> str:
    feedback_text = feedback.strip()
    if not feedback_text:
        raise ValueError("Enter a retry message before regenerating the strategy.")

    base_prompt_text = base_prompt.strip()
    memory_context = build_strategy_memory_context(memory)
    if not base_prompt_text:
        prompt = f"The user was not happy with the strategy because: {feedback_text}"
        return f"{memory_context}\n\n{prompt}".strip() if memory_context else prompt

    prompt = (
        f"Original user request:\n{base_prompt_text}\n\n"
        f"The user was not happy with the strategy because: {feedback_text}\n"
        "Return a corrected full strategy JSON."
    )
    return f"{memory_context}\n\n{prompt}".strip() if memory_context else prompt


def serialize_payload_for_display(payload) -> str:
    if payload is None:
        return ""
    if isinstance(payload, str):
        return payload
    try:
        return pretty_json(payload)
    except TypeError:
        return str(payload)


def compute_metrics(trades_df: pd.DataFrame, curve_df: pd.DataFrame, start_equity: float) -> dict:
    equity = curve_df["equity"].dropna()
    final_equity = float(equity.iloc[-1]) if not equity.empty else float(start_equity)
    total_return_pct = ((final_equity / float(start_equity)) - 1.0) * 100.0 if start_equity else 0.0

    pnl_series = trades_df["pnl_net_approx"] if "pnl_net_approx" in trades_df.columns else pd.Series(dtype=float)
    win_rate = float((pnl_series > 0).mean() * 100.0) if len(pnl_series) else 0.0

    if equity.empty:
        max_drawdown_pct = 0.0
        sharpe = np.nan
        equity_volatility_pct = 0.0
    else:
        running_peak = equity.cummax()
        drawdown = ((equity / running_peak) - 1.0) * 100.0
        max_drawdown_pct = float(drawdown.min())

        returns = equity.pct_change().dropna()
        returns_std = float(returns.std(ddof=0)) if len(returns) > 1 else 0.0
        equity_volatility_pct = float(np.sqrt(252.0) * returns_std * 100.0) if returns_std > 0 else 0.0
        if returns_std > 0:
            sharpe = float(np.sqrt(252.0) * returns.mean() / returns_std)
        else:
            sharpe = np.nan

    return {
        "final_equity": final_equity,
        "total_return_pct": total_return_pct,
        "win_rate_pct": win_rate,
        "max_drawdown_pct": max_drawdown_pct,
        "equity_volatility_pct": equity_volatility_pct,
        "sharpe": sharpe,
        "total_trades": int(len(trades_df)),
    }


def resolve_live_signal_label(entry_signal: bool, pause_signal: bool, exit_signal: bool, open_trade_count: int) -> str:
    if open_trade_count > 0:
        if exit_signal:
            return "IN POSITION / EXIT SIGNAL"
        return "IN POSITION"
    if pause_signal:
        return "PAUSED"
    if entry_signal:
        return "ENTRY SIGNAL"
    if exit_signal:
        return "EXIT SIGNAL"
    return "IDLE"


def build_order_book_frame(levels: list[dict]) -> pd.DataFrame:
    if not levels:
        return pd.DataFrame(columns=["price", "size"])

    frame = pd.DataFrame(levels)
    for column in ["price", "size"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def _resolve_live_price_prefix(product_id: str, interval: str) -> str:
    return f"{interval}_{str(product_id).strip().upper()}"


def _derive_live_market_column(price_prefix: str, field_name: str) -> str:
    return f"{price_prefix}_{field_name}"


def build_live_price_figure(
    all_data_df: pd.DataFrame,
    product_id: str,
    interval: str,
    trades_df: pd.DataFrame,
    final_state: dict,
) -> go.Figure:
    price_prefix = _resolve_live_price_prefix(product_id, interval)
    open_col = _derive_live_market_column(price_prefix, "open")
    high_col = _derive_live_market_column(price_prefix, "high")
    low_col = _derive_live_market_column(price_prefix, "low")
    close_col = _derive_live_market_column(price_prefix, "close")

    plot_df = all_data_df.tail(180).copy()
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=plot_df.index,
            open=plot_df[open_col],
            high=plot_df[high_col],
            low=plot_df[low_col],
            close=plot_df[close_col],
            name="Price",
        )
    )

    if not trades_df.empty:
        entry_idx = trades_df["entry_i"].astype(int).clip(lower=0, upper=len(all_data_df) - 1)
        exit_idx = trades_df["exit_i"].astype(int).clip(lower=0, upper=len(all_data_df) - 1)
        entry_times = [all_data_df.index[idx] for idx in entry_idx]
        exit_times = [all_data_df.index[idx] for idx in exit_idx]
        trade_directions = (
            trades_df["direction"].astype(str).str.strip().str.lower()
            if "direction" in trades_df.columns
            else pd.Series("long", index=trades_df.index)
        )
        entry_symbols = [
            "triangle-down" if direction == "short" else "triangle-up"
            for direction in trade_directions
        ]
        exit_symbols = [
            "triangle-up" if direction == "short" else "triangle-down"
            for direction in trade_directions
        ]
        entry_labels = [
            "Short entry" if direction == "short" else "Long entry"
            for direction in trade_directions
        ]
        exit_labels = [
            "Buy to cover" if direction == "short" else "Sell to close"
            for direction in trade_directions
        ]

        fig.add_trace(
            go.Scatter(
                x=entry_times,
                y=trades_df["entry_price"],
                mode="markers",
                marker={"symbol": entry_symbols, "size": 10, "color": "#111827"},
                text=entry_labels,
                hovertemplate="%{text}<br>%{x}<br>%{y:,.2f}<extra></extra>",
                name="Entries",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=exit_times,
                y=trades_df["exit_price"],
                mode="markers",
                marker={"symbol": exit_symbols, "size": 10, "color": "#2563eb"},
                text=exit_labels,
                hovertemplate="%{text}<br>%{x}<br>%{y:,.2f}<extra></extra>",
                name="Exits",
            )
        )

    open_trade_points = final_state.get("open_trades", [])
    if open_trade_points:
        open_entry_times = []
        open_entry_prices = []
        for trade in open_trade_points:
            entry_i = int(trade.get("entry_i", -1))
            if 0 <= entry_i < len(all_data_df):
                open_entry_times.append(all_data_df.index[entry_i])
                open_entry_prices.append(float(trade["entry_price"]))

        if open_entry_times:
            fig.add_trace(
                go.Scatter(
                    x=open_entry_times,
                    y=open_entry_prices,
                    mode="markers",
                    marker={"symbol": "diamond", "size": 11, "color": "#2563eb"},
                    name="Open Trades",
                )
            )

    fig.update_layout(
        title=f"{product_id} {interval} Live Market",
        xaxis_title="Time",
        yaxis_title="Price",
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
        xaxis_rangeslider_visible=False,
    )
    return fig


def _live_candles_for_lightweight_chart(all_data_df: pd.DataFrame, product_id: str, interval: str) -> list[dict]:
    if not isinstance(all_data_df, pd.DataFrame) or all_data_df.empty:
        return []
    price_prefix = _resolve_live_price_prefix(product_id, interval)
    open_col = _derive_live_market_column(price_prefix, "open")
    high_col = _derive_live_market_column(price_prefix, "high")
    low_col = _derive_live_market_column(price_prefix, "low")
    close_col = _derive_live_market_column(price_prefix, "close")
    needed = [open_col, high_col, low_col, close_col]
    if any(col not in all_data_df.columns for col in needed):
        return []

    frame = all_data_df[needed].tail(260).dropna().copy()
    candles = []
    for ts, row in frame.iterrows():
        timestamp = pd.Timestamp(ts)
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize("UTC")
        else:
            timestamp = timestamp.tz_convert("UTC")
        candles.append(
            {
                "time": int(timestamp.timestamp()),
                "open": float(row[open_col]),
                "high": float(row[high_col]),
                "low": float(row[low_col]),
                "close": float(row[close_col]),
            }
        )
    return candles


def _live_signal_markers(deployments: list[dict], product_id: str) -> list[dict]:
    markers = []
    colors = {"entry_allowed": "#16a34a", "exit_allowed": "#dc2626", "pause_allowed": "#f59e0b"}
    labels = {"entry_allowed": "Entry", "exit_allowed": "Exit", "pause_allowed": "Pause"}
    for deployment in deployments:
        meta = deployment.get("meta", {}) or {}
        if str(meta.get("product_id", "")).upper() != str(product_id).upper():
            continue
        if not bool(meta.get("active", True)):
            continue
        snapshot = deployment.get("snapshot", {}) or {}
        all_data_df = snapshot.get("all_data_df", pd.DataFrame())
        if not isinstance(all_data_df, pd.DataFrame) or all_data_df.empty:
            continue
        for key in ("entry_allowed", "exit_allowed", "pause_allowed"):
            if key not in all_data_df.columns:
                continue
            signal_times = all_data_df.index[all_data_df[key].fillna(False).astype(bool)]
            for ts in signal_times[-30:]:
                timestamp = pd.Timestamp(ts)
                if timestamp.tzinfo is None:
                    timestamp = timestamp.tz_localize("UTC")
                else:
                    timestamp = timestamp.tz_convert("UTC")
                markers.append(
                    {
                        "time": int(timestamp.timestamp()),
                        "position": "belowBar" if key == "entry_allowed" else "aboveBar",
                        "color": colors[key],
                        "shape": "arrowUp" if key == "entry_allowed" else "arrowDown",
                    }
                )
    return markers


def render_lightweight_live_chart(
    *,
    chart_id: str,
    product_id: str,
    candles: list[dict],
    markers: list[dict],
):
    if not candles:
        st.info(f"No live candles available yet for {product_id}.")
        return

    payload = json.dumps({"candles": candles, "markers": markers})
    components.html(
        f"""
        <div id="{chart_id}" style="height:360px;width:100%;"></div>
        <script src="https://unpkg.com/lightweight-charts@4.2.3/dist/lightweight-charts.standalone.production.js"></script>
        <script>
        const payload = {payload};
        const container = document.getElementById("{chart_id}");
        container.innerHTML = "";
        const chart = LightweightCharts.createChart(container, {{
          width: container.clientWidth,
          height: 360,
          layout: {{ background: {{ color: "#ffffff" }}, textColor: "#243d55" }},
          grid: {{ vertLines: {{ color: "#eef2f7" }}, horzLines: {{ color: "#eef2f7" }} }},
          rightPriceScale: {{ borderColor: "#d8e0ea" }},
          timeScale: {{ borderColor: "#d8e0ea", timeVisible: true, secondsVisible: false }}
        }});
        const series = chart.addCandlestickSeries({{
          upColor: "#16a34a",
          downColor: "#dc2626",
          borderUpColor: "#16a34a",
          borderDownColor: "#dc2626",
          wickUpColor: "#16a34a",
          wickDownColor: "#dc2626"
        }});
        series.setData(payload.candles);
        series.setMarkers(payload.markers);
        chart.timeScale().fitContent();
        window.addEventListener("resize", () => chart.applyOptions({{ width: container.clientWidth }}));
        </script>
        """,
        height=380,
    )


def schedule_live_deployment(
    strategy_payload: dict,
    source_label: str,
    *,
    library_id: str | None = None,
    portfolio_name: str = "",
):
    if not _can_access_live_terminal():
        raise PermissionError(
            "Live Terminal is not available for subscription accounts."
        )
    deploy_at = time.time()
    st.session_state.pending_live_deployments.append(
        {
            "strategy_payload": copy.deepcopy(strategy_payload),
            "source_label": str(source_label).strip() or "Strategy",
            "library_id": str(library_id).strip() if library_id else "",
            "portfolio_name": str(portfolio_name).strip(),
            "product_id": str(st.session_state.live_product_id).strip().upper(),
            "interval": str(st.session_state.live_interval).strip(),
            "candle_limit": int(st.session_state.live_candle_limit),
            "order_book_depth": int(st.session_state.live_order_book_depth),
            "deploy_at_epoch": float(deploy_at),
            "scheduled_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        }
    )


def render_deploy_strategy_button(
    strategy_payload: dict,
    button_key: str,
    source_label: str,
    button_label: str,
    *,
    library_id: str | None = None,
    portfolio_name: str = "",
):
    if not _can_access_live_terminal():
        st.caption("Live deployment is not included in the subscription plan.")
        return
    if isinstance(strategy_payload.get("portfolio"), dict):
        st.caption("Portfolio simulations are not deployable to the current single-market Live Terminal.")
        return
    st.caption(
        f"Live target: `{st.session_state.live_product_id}` / `{st.session_state.live_interval}`"
    )
    if st.button(button_label, key=button_key, use_container_width=True):
        schedule_live_deployment(
            strategy_payload,
            source_label,
            library_id=library_id,
            portfolio_name=portfolio_name,
        )
        st.session_state.pending_workspace_mode = "Live Terminal"
        st.rerun()


def persist_backtest_state(**state):
    st.session_state.last_backtest_state = copy.deepcopy(state)


def _extract_strategy_market(strategy_payload: dict) -> tuple[str, str]:
    try:
        backtester = load_backtester_module()
        results_df = backtester.strategy_to_results_df(strategy_payload)
        combinations = backtester.extract_interval_asset_combinations(results_df, strategy_payload)
    except Exception:
        return "n/a", "n/a"

    if not combinations:
        return "n/a", "n/a"
    interval, asset = combinations[0].split("_", 1)
    return interval, asset


def build_strategy_brief(strategy_payload: dict) -> str:
    direction = str(strategy_payload.get("direction", "n/a")).strip().lower()
    comparisons = strategy_payload.get("comparisons", [])
    risk_management = strategy_payload.get("risk_management", {})
    comparison_count = len(comparisons) if isinstance(comparisons, list) else 0

    portfolio = strategy_payload.get("portfolio")
    if isinstance(portfolio, dict):
        market_count = len(portfolio.get("markets", {}))
        book_count = len(portfolio.get("books", {}))
        snippets = [
            "PORTFOLIO",
            f"{market_count} markets",
            f"{book_count} books",
            f"{comparison_count} comparisons",
        ]
    else:
        snippets = [direction.upper(), f"{comparison_count} comparisons"]
    if isinstance(risk_management, dict):
        if risk_management.get("stop_loss_pct") is not None:
            snippets.append(f"SL {risk_management['stop_loss_pct']}%")
        if risk_management.get("take_profit_pct") is not None:
            snippets.append(f"TP {risk_management['take_profit_pct']}%")
        if risk_management.get("trailing_tp") is not None:
            snippets.append("Trailing TP")

    return " | ".join(snippets)


def build_strategy_library_item(
    *,
    library_id: str,
    source_label: str,
    strategy_payload: dict,
    metrics: dict,
    curve_df: pd.DataFrame,
    trades_df: pd.DataFrame,
) -> dict:
    interval, asset = _extract_strategy_market(strategy_payload)
    strategy_id = str(strategy_payload.get("strategy_id", "strategy")).strip() or "strategy"
    brief = build_strategy_brief(strategy_payload)
    display_title = f"{strategy_id} | {asset} | {float(metrics['total_return_pct']):.1f}% | {library_id[-6:]}"
    return {
        "library_id": library_id,
        "strategy_id": strategy_id,
        "source_label": source_label,
        "strategy": copy.deepcopy(strategy_payload),
        "metrics": copy.deepcopy(metrics),
        "curve_df": curve_df.copy(deep=True),
        "trades_df": trades_df.copy(deep=True),
        "interval": interval,
        "asset": asset,
        "brief": brief,
        "display_title": display_title,
        "deployed_count": 0,
    }


def sync_strategy_library_from_backtest_state(backtest_state: dict):
    if not backtest_state:
        return

    strategy_library = st.session_state.strategy_library
    run_id = str(backtest_state.get("run_id", "latest"))
    strategy_payload = backtest_state.get("strategy")
    metrics = backtest_state.get("metrics")
    curve_df = backtest_state.get("curve_df")
    trades_df = backtest_state.get("trades_df")
    if strategy_payload is None or metrics is None or curve_df is None or trades_df is None:
        return

    library_id = f"{run_id}_strategy"
    existing = strategy_library.get(library_id)
    deployed_count = int(existing.get("deployed_count", 0)) if isinstance(existing, dict) else 0
    item = build_strategy_library_item(
        library_id=library_id,
        source_label=strategy_payload.get("strategy_id", "Strategy"),
        strategy_payload=strategy_payload,
        metrics=metrics,
        curve_df=curve_df,
        trades_df=trades_df,
    )
    item["deployed_count"] = deployed_count
    strategy_library[library_id] = item


def get_strategy_library_items() -> list[dict]:
    strategy_library = st.session_state.strategy_library
    items = list(strategy_library.values())
    items.sort(key=lambda item: float(item["metrics"]["total_return_pct"]), reverse=True)
    return items


def compute_portfolio_metrics_from_items(strategy_items: list[dict]) -> tuple[dict, pd.DataFrame]:
    if not strategy_items:
        return {
            "final_equity": 0.0,
            "total_return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "equity_volatility_pct": 0.0,
            "sharpe": np.nan,
            "total_trades": 0,
            "strategy_count": 0,
        }, pd.DataFrame(columns=["equity"])

    normalized_series = []
    total_trades = 0
    for item in strategy_items:
        curve_df = item["curve_df"]
        equity = curve_df["equity"].dropna().astype(float)
        if equity.empty:
            continue
        base = float(equity.iloc[0]) if float(equity.iloc[0]) != 0 else 1.0
        normalized = equity / base
        normalized_series.append(normalized.rename(item["library_id"]))
        total_trades += int(item["metrics"]["total_trades"])

    if not normalized_series:
        return {
            "final_equity": 0.0,
            "total_return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "equity_volatility_pct": 0.0,
            "sharpe": np.nan,
            "total_trades": total_trades,
            "strategy_count": len(strategy_items),
        }, pd.DataFrame(columns=["equity"])

    merged = pd.concat(normalized_series, axis=1).sort_index().ffill().fillna(1.0)
    portfolio_curve = merged.mean(axis=1).to_frame(name="equity")
    portfolio_curve["equity"] = portfolio_curve["equity"] * 10000.0
    metrics = compute_metrics(pd.DataFrame(), portfolio_curve, 10000.0)
    metrics["total_trades"] = total_trades
    metrics["strategy_count"] = len(strategy_items)
    return metrics, portfolio_curve


def get_portfolio_items(portfolio: dict) -> list[dict]:
    strategy_library = st.session_state.strategy_library
    return [
        strategy_library[strategy_id]
        for strategy_id in portfolio.get("strategy_ids", [])
        if strategy_id in strategy_library
    ]


def render_strategy_card(item: dict, *, prefix: str, show_deploy: bool = False, portfolio_name: str = ""):
    metrics = item["metrics"]
    chip_html = (
        f"<div class='pq-chip-row'>"
        f"<span class='pq-chip'>{item['asset']}</span>"
        f"<span class='pq-chip'>{item['interval']}</span>"
        f"<span class='pq-chip'>Return {float(metrics['total_return_pct']):.1f}%</span>"
        f"<span class='pq-chip'>DD {float(metrics['max_drawdown_pct']):.1f}%</span>"
        f"<span class='pq-chip'>Trades {int(metrics['total_trades'])}</span>"
        f"</div>"
    )
    st.markdown(
        (
            "<div class='pq-card'>"
            f"<div class='pq-card-title'>{item['strategy_id']}</div>"
            f"<div class='pq-card-copy'>{item['brief']}</div>"
            f"{chip_html}"
            "</div>"
        ),
        unsafe_allow_html=True,
    )
    action_col, meta_col = st.columns([0.34, 0.66])
    with action_col:
        if show_deploy:
            render_deploy_strategy_button(
                item["strategy"],
                button_key=f"deploy_{prefix}_{item['library_id']}",
                source_label=item["source_label"],
                button_label="Deploy To Live",
                library_id=item["library_id"],
                portfolio_name=portfolio_name,
            )
    with meta_col:
        deployed_count = int(item.get("deployed_count", 0))
        if deployed_count > 0:
            st.caption(f"Deployed `{deployed_count}` time(s)")

    with st.expander("Show More"):
        st.json(item["strategy"])
        _render_safe_dataframe(item["trades_df"].tail(20), show_index=True)


def render_strategy_card_grid(
    items: list[dict],
    *,
    prefix: str,
    show_deploy: bool = False,
    portfolio_name: str = "",
    empty_message: str = "No strategies available.",
):
    if not items:
        st.info(empty_message)
        return

    columns = st.columns(2, gap="large")
    for index, item in enumerate(items):
        with columns[index % 2]:
            render_strategy_card(
                item,
                prefix=f"{prefix}_{index}",
                show_deploy=show_deploy,
                portfolio_name=portfolio_name,
            )


def build_portfolio_sortable_containers() -> tuple[list[dict], dict[str, str]]:
    strategy_items = get_strategy_library_items()
    assigned_ids = {
        strategy_id
        for portfolio in st.session_state.portfolios
        for strategy_id in portfolio.get("strategy_ids", [])
    }
    available_items = [item for item in strategy_items if item["library_id"] not in assigned_ids]

    token_to_strategy_id = {}
    containers = [{"header": "Research Pool", "items": []}]
    for item in available_items:
        token_to_strategy_id[item["display_title"]] = item["library_id"]
        containers[0]["items"].append(item["display_title"])

    for portfolio in st.session_state.portfolios:
        items = []
        for strategy_id in portfolio.get("strategy_ids", []):
            item = st.session_state.strategy_library.get(strategy_id)
            if item is None:
                continue
            token_to_strategy_id[item["display_title"]] = item["library_id"]
            items.append(item["display_title"])
        containers.append({"header": portfolio["name"], "items": items})

    return containers, token_to_strategy_id


def apply_portfolio_sortable_result(sorted_containers: list[dict], token_to_strategy_id: dict[str, str]):
    if not sorted_containers:
        return

    updated_portfolios = []
    for index, portfolio in enumerate(st.session_state.portfolios, start=1):
        container = sorted_containers[index] if index < len(sorted_containers) else {"items": []}
        strategy_ids = [
            token_to_strategy_id[token]
            for token in container.get("items", [])
            if token in token_to_strategy_id
        ]
        updated_portfolios.append({**portfolio, "strategy_ids": strategy_ids})

    if updated_portfolios != st.session_state.portfolios:
        st.session_state.portfolios = updated_portfolios
        st.session_state.portfolio_state_version += 1


def render_portfolio_workbench():
    st.markdown("<div class='pq-section-title'>Portfolio Workbench</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='pq-section-subtitle'>Drag backtested strategies from the research pool into portfolios. "
        "Each portfolio updates its combined backtest view immediately.</div>",
        unsafe_allow_html=True,
    )

    if not st.session_state.strategy_library:
        st.info("Backtest at least one strategy to populate the research pool.")
        return

    containers, token_to_strategy_id = build_portfolio_sortable_containers()
    sorted_containers = sort_items(
        containers,
        multi_containers=True,
        direction="horizontal",
        key=f"portfolio_sortables_{st.session_state.portfolio_state_version}",
        custom_style="""
            .sortable-component { gap: 0.8rem; }
            .sortable-container { min-width: 260px; background: rgba(255,255,255,0.88); border-radius: 18px; border: 1px solid rgba(36,61,85,0.12); padding: 0.6rem; }
            .sortable-container-header { font-weight: 700; color: #243d55; margin-bottom: 0.45rem; }
            .sortable-item { background: #edf3f8; color: #29445b; border-radius: 12px; padding: 0.45rem 0.55rem; margin-bottom: 0.35rem; font-size: 0.85rem; }
        """,
    )
    apply_portfolio_sortable_result(sorted_containers, token_to_strategy_id)

    strategy_items = get_strategy_library_items()
    assigned_ids = {
        strategy_id
        for portfolio in st.session_state.portfolios
        for strategy_id in portfolio.get("strategy_ids", [])
    }
    research_pool_items = [item for item in strategy_items if item["library_id"] not in assigned_ids]

    st.markdown("<div class='pq-section-subtitle'>Research Pool Snapshot</div>", unsafe_allow_html=True)
    st.caption("These are the unassigned backtested strategies ready to be dragged into a portfolio.")
    render_strategy_card_grid(
        research_pool_items,
        prefix="research_pool",
        show_deploy=True,
        empty_message="All strategies are currently assigned to portfolios.",
    )

    for portfolio in st.session_state.portfolios:
        items = get_portfolio_items(portfolio)
        metrics, portfolio_curve = compute_portfolio_metrics_from_items(items)
        sharpe_value = float(metrics["sharpe"])
        sharpe_label = "n/a" if np.isnan(sharpe_value) else f"{sharpe_value:.2f}"
        portfolio_col, deploy_col = st.columns([0.72, 0.28])
        with portfolio_col:
            st.markdown(
                (
                    "<div class='pq-card'>"
                    f"<div class='pq-card-title'>{portfolio['name']}</div>"
                    f"<div class='pq-card-copy'>{len(items)} strategies | Equal-weight blended backtest view</div>"
                    f"<div class='pq-chip-row'>"
                    f"<span class='pq-chip'>Return {float(metrics['total_return_pct']):.1f}%</span>"
                    f"<span class='pq-chip'>DD {float(metrics['max_drawdown_pct']):.1f}%</span>"
                    f"<span class='pq-chip'>Sharpe {sharpe_label}</span>"
                    f"<span class='pq-chip'>Trades {int(metrics['total_trades'])}</span>"
                    "</div></div>"
                ),
                unsafe_allow_html=True,
            )
        with deploy_col:
            deploy_disabled = not items
            if st.button(
                "Deploy Portfolio",
                key=f"deploy_portfolio_{portfolio['id']}",
                use_container_width=True,
                disabled=deploy_disabled,
            ):
                for item in items:
                    schedule_live_deployment(
                        item["strategy"],
                        f"{portfolio['name']} / {item['source_label']}",
                        library_id=item["library_id"],
                        portfolio_name=portfolio["name"],
                    )
                st.rerun()

        if items:
            render_strategy_card_grid(
                items,
                prefix=f"portfolio_{portfolio['id']}",
                show_deploy=True,
                portfolio_name=portfolio["name"],
            )
        else:
            st.caption(f"`{portfolio['name']}` is empty. Drag a strategy into it to create a live-ready portfolio.")

        if not portfolio_curve.empty:
            with st.expander(f"Show {portfolio['name']} Backtest"):
                st.plotly_chart(build_equity_figure(portfolio_curve), use_container_width=True)
                member_frame = pd.DataFrame(
                    [
                        {
                            "Strategy": item["strategy_id"],
                            "Asset": item["asset"],
                            "Interval": item["interval"],
                            "Return %": float(item["metrics"]["total_return_pct"]),
                            "Drawdown %": float(item["metrics"]["max_drawdown_pct"]),
                        }
                        for item in items
                    ]
                )
                if not member_frame.empty:
                    _render_safe_dataframe(member_frame)


def run_strategy_backtest(
    backtester,
    strategy_payload,
    evaluation_config: dict | None = None,
    *,
    market_data_fetcher=None,
) -> dict:
    """Compile the full fetched history once, then simulate one selected window."""
    logs_buffer = io.StringIO()
    with contextlib.redirect_stdout(logs_buffer):
        strategy, results_df, all_data_df = backtester.build_backtest_inputs(
            strategy_payload,
            market_data_fetcher=market_data_fetcher,
        )

    requested_config = evaluation_config or {}
    requested_test_window = requested_config.get(
        "test_window",
        (
            requested_config.get("test_start_percent", DEFAULT_TEST_WINDOW[0]),
            requested_config.get("test_end_percent", DEFAULT_TEST_WINDOW[1]),
        ),
    )
    config = normalize_evaluation_config(
        calibration_enabled=bool(
            requested_config.get("calibration_enabled", True)
        ),
        calibration_percent=requested_config.get(
            "calibration_percent",
            DEFAULT_CALIBRATION_PERCENT,
        ),
        test_window=requested_test_window,
    )

    from portfolio_engine import (
        evaluate_portfolio_compiled_frame,
        is_portfolio_strategy,
    )
    if is_portfolio_strategy(strategy):
        with contextlib.redirect_stdout(logs_buffer):
            evaluation_result = evaluate_portfolio_compiled_frame(
                all_data_df,
                strategy,
                lambda trades, curve: compute_metrics(
                    trades,
                    curve,
                    backtester.START_EQUITY,
                ),
                calibration_enabled=config["calibration_enabled"],
                calibration_percent=config["calibration_percent"],
                test_window=(
                    config["test_start_percent"],
                    config["test_end_percent"],
                ),
                start_equity=backtester.START_EQUITY,
                fee_rate=backtester.FEE_RATE,
            )
        return {
            "strategy": strategy,
            "results_df": results_df,
            **evaluation_result,
            "logs_text": logs_buffer.getvalue().strip(),
        }

    def run_period(period_df: pd.DataFrame):
        with contextlib.redirect_stdout(logs_buffer):
            return backtester.run_backtest(
                period_df,
                strategy_payload=strategy,
            )

    evaluation_result = evaluate_compiled_frame(
        all_data_df,
        run_period,
        lambda trades, curve: compute_metrics(
            trades,
            curve,
            backtester.START_EQUITY,
        ),
        calibration_enabled=config["calibration_enabled"],
        calibration_percent=config["calibration_percent"],
        test_window=(
            config["test_start_percent"],
            config["test_end_percent"],
        ),
    )

    return {
        "strategy": strategy,
        "results_df": results_df,
        **evaluation_result,
        "logs_text": logs_buffer.getvalue().strip(),
    }


def build_equity_figure(curve_df: pd.DataFrame, *, compact: bool = False) -> go.Figure:
    fig = go.Figure()
    equity = pd.to_numeric(curve_df["equity"], errors="coerce")
    fig.add_trace(
        go.Scatter(
            x=curve_df.index,
            y=equity,
            mode="lines",
            name="Equity",
            line={"width": 2.0, "color": "#2962ff"},
            fill="tozeroy" if compact else None,
            fillcolor="rgba(41, 98, 255, 0.07)" if compact else None,
            hovertemplate="Equity %{y:,.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        title_text="" if compact else "Portfolio Equity",
        xaxis_title=None if compact else "Time",
        yaxis_title=None if compact else "Equity",
        height=280 if compact else None,
        margin={"l": 12, "r": 12, "t": 16 if compact else 50, "b": 12 if compact else 20},
        template="plotly_white",
        hovermode="x unified",
        showlegend=not compact,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    if compact:
        finite_equity = equity[np.isfinite(equity)]
        if not finite_equity.empty:
            equity_min = float(finite_equity.min())
            equity_max = float(finite_equity.max())
            padding = max((equity_max - equity_min) * 0.12, abs(equity_max) * 0.005, 1.0)
            fig.update_yaxes(range=[equity_min - padding, equity_max + padding])
        fig.update_xaxes(showgrid=False, rangeslider_visible=False, fixedrange=True, zeroline=False)
        fig.update_yaxes(
            showgrid=True,
            gridcolor="rgba(0, 0, 0, 0.08)",
            fixedrange=True,
            zeroline=False,
            side="right",
            tickformat=",.0f",
        )
    return fig


def build_backtest_market_preview_figure(
    all_data_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    strategy: dict,
    backtester,
) -> go.Figure:
    """Small, static result-card preview. Detailed analysis belongs in Chart Suite."""
    price_col = _resolve_primary_price_column(all_data_df, backtester, strategy)
    if price_col is None:
        raise ValueError("Could not find a primary close column for the market preview.")
    trades_df = _chart_trades_for_price_col(trades_df, price_col)

    # A thumbnail should stay readable; the full history remains available in Chart Suite.
    preview_frame = all_data_df.tail(min(DEFAULT_MARKET_VIEW_CANDLES, 100))
    open_col = _derive_market_field_column(price_col, "open")
    high_col = _derive_market_field_column(price_col, "high")
    low_col = _derive_market_field_column(price_col, "low")
    has_ohlc = all(
        column_name is not None and column_name in preview_frame.columns
        for column_name in (open_col, high_col, low_col)
    )
    fig = go.Figure()
    if has_ohlc:
        fig.add_trace(
            go.Candlestick(
                x=preview_frame.index,
                open=pd.to_numeric(preview_frame[open_col], errors="coerce"),
                high=pd.to_numeric(preview_frame[high_col], errors="coerce"),
                low=pd.to_numeric(preview_frame[low_col], errors="coerce"),
                close=pd.to_numeric(preview_frame[price_col], errors="coerce"),
                increasing_line_color="#089981",
                increasing_fillcolor="#089981",
                decreasing_line_color="#f23645",
                decreasing_fillcolor="#f23645",
                whiskerwidth=0.35,
                hovertemplate=(
                    "%{x}<br>Open %{open:,.2f}<br>High %{high:,.2f}"
                    "<br>Low %{low:,.2f}<br>Close %{close:,.2f}<extra></extra>"
                ),
                showlegend=False,
            )
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=preview_frame.index,
                y=pd.to_numeric(preview_frame[price_col], errors="coerce"),
                mode="lines",
                line={"width": 2, "color": "#2962ff"},
                hovertemplate="%{x}<br>%{y:,.2f}<extra></extra>",
                showlegend=False,
            )
        )

    if not trades_df.empty:
        is_short_strategy = str(strategy.get("direction", "long")).strip().lower() == "short"
        preview_start = len(all_data_df) - len(preview_frame)
        entry_x, entry_y, exit_x, exit_y, exit_colors = [], [], [], [], []
        for trade in trades_df.itertuples(index=False):
            entry_i = int(trade.entry_i)
            exit_i = int(trade.exit_i)
            if preview_start <= entry_i < len(all_data_df):
                entry_x.append(all_data_df.index[entry_i])
                entry_y.append(float(trade.entry_price))
            if preview_start <= exit_i < len(all_data_df):
                exit_x.append(all_data_df.index[exit_i])
                exit_y.append(float(trade.exit_price))
                exit_colors.append("#f23645")

        if entry_x:
            fig.add_trace(
                go.Scatter(
                    x=entry_x,
                    y=entry_y,
                    mode="markers",
                    marker={
                        "symbol": "triangle-down" if is_short_strategy else "triangle-up",
                        "size": 8,
                        "color": "#111827",
                        "line": {"width": 0, "color": "#111827"},
                    },
                    hovertemplate=(
                        ("Short entry" if is_short_strategy else "Long entry")
                        + "<br>%{x}<br>%{y:,.2f}<extra></extra>"
                    ),
                    showlegend=False,
                )
            )
        if exit_x:
            fig.add_trace(
                go.Scatter(
                    x=exit_x,
                    y=exit_y,
                    mode="markers",
                    marker={
                        "symbol": "triangle-up" if is_short_strategy else "triangle-down",
                        "size": 8,
                        "color": exit_colors,
                        "line": {"width": 0, "color": "#f23645"},
                    },
                    hovertemplate=(
                        ("Buy to cover" if is_short_strategy else "Sell to close")
                        + "<br>%{x}<br>%{y:,.2f}<extra></extra>"
                    ),
                    showlegend=False,
                )
            )

    fig.update_layout(
        title_text="",
        template="plotly_white",
        height=280,
        margin={"l": 12, "r": 12, "t": 16, "b": 12},
        hovermode="closest",
        dragmode=False,
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(
        fixedrange=True,
        showgrid=False,
        rangeslider_visible=False,
        zeroline=False,
    )
    fig.update_yaxes(
        fixedrange=True,
        showgrid=True,
        gridcolor="rgba(0, 0, 0, 0.08)",
        zeroline=False,
        side="right",
        tickformat=",.2f",
    )
    return fig


def build_drawdown_figure(curve_df: pd.DataFrame) -> go.Figure:
    equity = curve_df["equity"].dropna()
    running_peak = equity.cummax()
    drawdown = ((equity / running_peak) - 1.0) * 100.0

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=drawdown.index,
            y=drawdown,
            mode="lines",
            fill="tozeroy",
            name="Drawdown",
            line={"width": 2},
        )
    )
    fig.update_layout(
        title="Drawdown",
        xaxis_title="Time",
        yaxis_title="Drawdown (%)",
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
    )
    return fig


def _ordered_unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


def _split_market_column_name(column_name: str) -> tuple[str, str]:
    parts = str(column_name).split("_")
    if len(parts) < 3:
        return "", str(column_name)
    return "_".join(parts[:2]), "_".join(parts[2:])


def _derive_market_field_column(base_close_col: str, field_name: str) -> str | None:
    if base_close_col.endswith("_close"):
        return f"{base_close_col[:-len('_close')]}_{field_name}"
    if base_close_col.endswith("_close_kalman"):
        return f"{base_close_col[:-len('_close_kalman')]}_{field_name}"
    return None


def _resolve_primary_price_column(
    all_data_df: pd.DataFrame,
    backtester,
    strategy: dict | None = None,
) -> str | None:
    resolver = getattr(backtester, "resolve_execution_price_col", None)
    if callable(resolver):
        try:
            return resolver(all_data_df, strategy_payload=strategy)
        except Exception:
            pass

    configured_price_col = getattr(backtester, "PRICE_COL", None)
    if configured_price_col in all_data_df.columns:
        return configured_price_col

    close_candidates = [col for col in all_data_df.columns if col.endswith("_close")]
    if close_candidates:
        return close_candidates[0]

    kalman_close_candidates = [col for col in all_data_df.columns if col.endswith("_close_kalman")]
    if kalman_close_candidates:
        return kalman_close_candidates[0]

    return None


def _chart_trades_for_price_col(
    trades_df: pd.DataFrame,
    price_col: str,
) -> pd.DataFrame:
    """Keep a single price chart honest when a portfolio traded several markets."""
    if not isinstance(trades_df, pd.DataFrame) or trades_df.empty:
        return trades_df
    if "price_col" not in trades_df.columns:
        return trades_df
    return trades_df.loc[
        trades_df["price_col"].astype(str) == str(price_col)
    ].copy()


def _collect_used_market_columns(
    backtester,
    strategy: dict,
    results_df: pd.DataFrame,
    all_data_df: pd.DataFrame,
) -> list[str]:
    expressions = backtester.collect_strategy_expression_strings(results_df, strategy)
    extracted_tokens = backtester.extract_innermost_parentheses_from_strings(expressions)
    return _ordered_unique(
        token.strip()
        for token in extracted_tokens
        if isinstance(token, str) and token.strip() in all_data_df.columns
    )


def _panel_key_for_indicator(prefix: str, field_name: str, primary_prefix: str) -> str | None:
    lowered = field_name.lower()

    if lowered in {"open", "high", "low", "close", "volume"}:
        return None

    if lowered == "close_kalman" or lowered.startswith(
        ("sma-", "ema-", "bollingerupper-", "bollingermid-", "bollingerlower-")
    ):
        return "price" if prefix == primary_prefix else f"Price Overlay [{prefix}]"

    if lowered.startswith("rsi-"):
        return "RSI"

    if lowered.startswith(("macdline", "macdsignal", "macdhist")):
        return f"MACD [{prefix}]"

    if lowered.startswith("bollingerwidth-"):
        return f"Bollinger Width [{prefix}]"

    return f"{field_name} [{prefix}]"


def _indicator_panel_sort_key(panel_key: str) -> tuple[int, str]:
    if panel_key.startswith("Price Overlay"):
        return (0, panel_key)
    if panel_key == "RSI":
        return (1, panel_key)
    if panel_key.startswith("MACD"):
        return (2, panel_key)
    if panel_key.startswith("Bollinger Width"):
        return (3, panel_key)
    return (4, panel_key)


def _series_label(column_name: str, primary_prefix: str) -> str:
    prefix, field_name = _split_market_column_name(column_name)
    if prefix and prefix != primary_prefix:
        return f"{field_name} [{prefix}]"
    return field_name


def build_backtest_market_figure(
    all_data_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    strategy: dict,
    results_df: pd.DataFrame,
    backtester,
    *,
    include_indicators: bool = True,
    compact: bool = False,
) -> go.Figure:
    price_col = _resolve_primary_price_column(all_data_df, backtester, strategy)
    if price_col is None:
        raise ValueError("Could not find a primary close column to render the backtest market chart.")
    trades_df = _chart_trades_for_price_col(trades_df, price_col)

    open_col = _derive_market_field_column(price_col, "open")
    high_col = _derive_market_field_column(price_col, "high")
    low_col = _derive_market_field_column(price_col, "low")
    volume_col = _derive_market_field_column(price_col, "volume")

    required_price_cols = [open_col, high_col, low_col, price_col]
    missing_price_cols = [col for col in required_price_cols if col not in all_data_df.columns]
    if missing_price_cols:
        raise KeyError(f"Missing OHLC columns for chart rendering: {', '.join(missing_price_cols)}")

    primary_prefix, _ = _split_market_column_name(price_col)
    used_market_cols = _collect_used_market_columns(backtester, strategy, results_df, all_data_df)

    price_overlay_cols: list[str] = []
    indicator_panels: dict[str, list[str]] = {}

    if include_indicators:
        for column_name in used_market_cols:
            if column_name not in all_data_df.columns:
                continue
            if not pd.to_numeric(all_data_df[column_name], errors="coerce").notna().any():
                continue

            prefix, field_name = _split_market_column_name(column_name)
            panel_key = _panel_key_for_indicator(prefix, field_name, primary_prefix)
            if panel_key is None:
                continue
            if panel_key == "price":
                if column_name != price_col:
                    price_overlay_cols.append(column_name)
                continue
            indicator_panels.setdefault(panel_key, []).append(column_name)

    price_overlay_cols = _ordered_unique(price_overlay_cols)
    indicator_panels = {
        panel_key: _ordered_unique(columns)
        for panel_key, columns in indicator_panels.items()
        if columns
    }
    ordered_panel_keys = sorted(indicator_panels.keys(), key=_indicator_panel_sort_key)

    has_volume = bool(include_indicators and volume_col and volume_col in all_data_df.columns)
    subplot_titles = ["Price + Trades"]
    if has_volume:
        subplot_titles.append("Volume")
    subplot_titles.extend(ordered_panel_keys)

    row_weights = [0.58]
    if has_volume:
        row_weights.append(0.18)
    row_weights.extend([0.22] * len(ordered_panel_keys))
    total_weight = float(sum(row_weights))
    row_heights = [weight / total_weight for weight in row_weights]

    fig = make_subplots(
        rows=len(subplot_titles),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=row_heights,
        subplot_titles=subplot_titles,
    )

    fig.add_trace(
        go.Candlestick(
            x=all_data_df.index,
            open=all_data_df[open_col],
            high=all_data_df[high_col],
            low=all_data_df[low_col],
            close=all_data_df[price_col],
            name=_series_label(price_col, primary_prefix),
        ),
        row=1,
        col=1,
    )

    for column_name in price_overlay_cols:
        fig.add_trace(
            go.Scatter(
                x=all_data_df.index,
                y=all_data_df[column_name],
                mode="lines",
                name=_series_label(column_name, primary_prefix),
                line={"width": 1.6},
            ),
            row=1,
            col=1,
        )

    if not trades_df.empty:
        is_short_strategy = str(strategy.get("direction", "long")).strip().lower() == "short"
        entry_x = []
        entry_y = []
        entry_text = []
        exit_x = []
        exit_y = []
        exit_text = []
        exit_colors = []

        for trade in trades_df.itertuples(index=False):
            entry_i = int(trade.entry_i)
            exit_i = int(trade.exit_i)
            pnl_net = float(getattr(trade, "pnl_net_approx", trade.pnl_raw))

            if 0 <= entry_i < len(all_data_df.index):
                entry_x.append(all_data_df.index[entry_i])
                entry_y.append(float(trade.entry_price))
                entry_text.append(
                    "<br>".join(
                        [
                            f"Trade {trade.trade_id}",
                            f"{'Short entry' if is_short_strategy else 'Long entry'}: "
                            f"{float(trade.entry_price):.2f}",
                            f"Qty: {float(trade.qty):.4f}",
                        ]
                    )
                )

            if 0 <= exit_i < len(all_data_df.index):
                exit_x.append(all_data_df.index[exit_i])
                exit_y.append(float(trade.exit_price))
                exit_text.append(
                    "<br>".join(
                        [
                            f"Trade {trade.trade_id}",
                            f"{'Buy to cover' if is_short_strategy else 'Sell to close'}: "
                            f"{float(trade.exit_price):.2f}",
                            f"Reason: {trade.exit_reason}",
                            f"Net PnL: {pnl_net:.2f}",
                        ]
                    )
                )
                exit_colors.append("#16a34a" if pnl_net >= 0 else "#dc2626")

        if entry_x:
            fig.add_trace(
                go.Scatter(
                    x=entry_x,
                    y=entry_y,
                    mode="markers",
                    name="Entries",
                    marker={
                        "symbol": "triangle-down" if is_short_strategy else "triangle-up",
                        "size": 11,
                        "color": "#111827",
                        "line": {"width": 1, "color": "#111827"},
                    },
                    text=entry_text,
                    hovertemplate="%{text}<extra></extra>",
                ),
                row=1,
                col=1,
            )

        if exit_x:
            fig.add_trace(
                go.Scatter(
                    x=exit_x,
                    y=exit_y,
                    mode="markers",
                    name="Exits",
                    marker={
                        "symbol": "triangle-up" if is_short_strategy else "triangle-down",
                        "size": 11,
                        "color": exit_colors,
                        "line": {"width": 1, "color": "#111827"},
                    },
                    text=exit_text,
                    hovertemplate="%{text}<extra></extra>",
                ),
                row=1,
                col=1,
            )

    next_row = 2
    if has_volume:
        volume_values = pd.to_numeric(all_data_df[volume_col], errors="coerce").fillna(0.0)
        volume_colors = np.where(
            pd.to_numeric(all_data_df[price_col], errors="coerce")
            >= pd.to_numeric(all_data_df[open_col], errors="coerce"),
            "#16a34a",
            "#dc2626",
        )
        fig.add_trace(
            go.Bar(
                x=all_data_df.index,
                y=volume_values,
                name="Volume",
                marker_color=volume_colors,
                opacity=0.55,
            ),
            row=next_row,
            col=1,
        )
        next_row += 1

    for panel_key in ordered_panel_keys:
        for column_name in indicator_panels[panel_key]:
            _, field_name = _split_market_column_name(column_name)
            series = pd.to_numeric(all_data_df[column_name], errors="coerce")
            is_macd_hist = field_name.lower().startswith("macdhist")

            if is_macd_hist:
                hist_colors = np.where(series.fillna(0.0) >= 0, "#16a34a", "#dc2626")
                fig.add_trace(
                    go.Bar(
                        x=all_data_df.index,
                        y=series,
                        name=_series_label(column_name, primary_prefix),
                        marker_color=hist_colors,
                        opacity=0.45,
                    ),
                    row=next_row,
                    col=1,
                )
            else:
                fig.add_trace(
                    go.Scatter(
                        x=all_data_df.index,
                        y=series,
                        mode="lines",
                        name=_series_label(column_name, primary_prefix),
                        line={"width": 1.6},
                    ),
                    row=next_row,
                    col=1,
                )

        if panel_key == "RSI":
            fig.add_hline(y=70, line_dash="dot", line_color="#9ca3af", row=next_row, col=1)
            fig.add_hline(y=30, line_dash="dot", line_color="#9ca3af", row=next_row, col=1)
            fig.update_yaxes(range=[0, 100], row=next_row, col=1)
        elif panel_key.startswith("MACD"):
            fig.add_hline(y=0, line_dash="dot", line_color="#9ca3af", row=next_row, col=1)

        next_row += 1

    fig.update_layout(
        title="Backtest Market View",
        template="plotly_white",
        hovermode="x unified",
        height=300 if compact else 760 + (220 * len(ordered_panel_keys)),
        margin={"l": 12 if compact else 20, "r": 12 if compact else 20, "t": 44 if compact else 60, "b": 12 if compact else 20},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "xanchor": "left", "x": 0},
    )
    fig.update_xaxes(rangeslider_visible=False, showgrid=True, gridcolor="#e5e7eb")
    fig.update_yaxes(showgrid=True, gridcolor="#e5e7eb")
    fig.update_yaxes(title_text="Price", row=1, col=1)
    if has_volume:
        fig.update_yaxes(title_text="Volume", row=2, col=1)

    if len(all_data_df.index) > DEFAULT_MARKET_VIEW_CANDLES:
        initial_start = all_data_df.index[-DEFAULT_MARKET_VIEW_CANDLES]
        initial_end = all_data_df.index[-1]
        fig.update_xaxes(range=[initial_start, initial_end])

    fig.update_layout(dragmode=False if compact else "pan")
    if compact:
        fig.update_layout(
            title=None,
            hovermode="x unified",
            showlegend=False,
        )
        fig.update_yaxes(fixedrange=True)

    return fig


def _lw_time(ts) -> int:
    timestamp = pd.Timestamp(ts)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return int(timestamp.timestamp())


def _lw_series_data(frame: pd.DataFrame, column_name: str) -> list[dict]:
    if column_name not in frame.columns:
        return []
    values = pd.to_numeric(frame[column_name], errors="coerce")
    return [
        {"time": _lw_time(ts), "value": float(value)}
        for ts, value in values.dropna().items()
    ]


def build_backtest_lightweight_payload(
    all_data_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    strategy: dict,
    results_df: pd.DataFrame,
    backtester,
    *,
    max_points: int = 20000,
) -> dict:
    price_col = _resolve_primary_price_column(all_data_df, backtester, strategy)
    if price_col is None:
        raise ValueError("Could not find a primary close column to render the chart suite.")
    trades_df = _chart_trades_for_price_col(trades_df, price_col)

    open_col = _derive_market_field_column(price_col, "open")
    high_col = _derive_market_field_column(price_col, "high")
    low_col = _derive_market_field_column(price_col, "low")
    required_price_cols = [open_col, high_col, low_col, price_col]
    missing_price_cols = [col for col in required_price_cols if col not in all_data_df.columns]
    if missing_price_cols:
        raise KeyError(f"Missing OHLC columns for chart suite: {', '.join(missing_price_cols)}")

    frame = all_data_df.tail(max_points).copy()
    first_visible_i = max(0, len(all_data_df) - len(frame))
    primary_prefix, _ = _split_market_column_name(price_col)
    used_market_cols = _collect_used_market_columns(backtester, strategy, results_df, all_data_df)
    candles = []
    for ts, row in frame[[open_col, high_col, low_col, price_col]].dropna().iterrows():
        candles.append(
            {
                "time": _lw_time(ts),
                "open": float(row[open_col]),
                "high": float(row[high_col]),
                "low": float(row[low_col]),
                "close": float(row[price_col]),
            }
        )

    colors = ["#2563eb", "#7c3aed", "#0891b2", "#ea580c", "#16a34a", "#dc2626", "#9333ea", "#0f766e"]
    price_overlays = []
    indicators = []
    for column_name in used_market_cols:
        if column_name not in frame.columns or column_name == price_col:
            continue
        prefix, field_name = _split_market_column_name(column_name)
        panel_key = _panel_key_for_indicator(prefix, field_name, primary_prefix)
        data = _lw_series_data(frame, column_name)
        if not data or panel_key is None:
            continue
        item = {
            "name": _series_label(column_name, primary_prefix),
            "panel": panel_key,
            "data": data,
            "color": colors[(len(price_overlays) + len(indicators)) % len(colors)],
        }
        if panel_key == "price":
            price_overlays.append(item)
        else:
            indicators.append(item)

    markers = []
    trade_segments = []
    is_short_strategy = str(strategy.get("direction", "long")).strip().lower() == "short"
    visible_index = set(range(first_visible_i, len(all_data_df)))
    if isinstance(trades_df, pd.DataFrame) and not trades_df.empty:
        for trade in trades_df.itertuples(index=False):
            entry_i = int(trade.entry_i)
            exit_i = int(trade.exit_i)
            trade_direction = str(
                getattr(trade, "direction", strategy.get("direction", "long"))
            ).strip().lower()
            is_short_trade = trade_direction == "short"
            pnl_net = float(getattr(trade, "pnl_net_approx", trade.pnl_raw))
            is_winner = pnl_net >= 0
            outcome_color = "#15803d" if is_winner else "#dc2626"
            notional = abs(float(trade.entry_price) * float(trade.qty))
            pnl_pct = (pnl_net / notional * 100.0) if notional > 0 else 0.0
            if entry_i in visible_index:
                markers.append(
                    {
                        "time": _lw_time(all_data_df.index[entry_i]),
                        "position": "aboveBar" if is_short_trade else "belowBar",
                        "color": "#111827",
                        "shape": "arrowDown" if is_short_trade else "arrowUp",
                        "text": f"OPEN {'SHORT' if is_short_trade else 'LONG'} #{int(trade.trade_id)}",
                    }
                )
            if exit_i in visible_index:
                markers.append(
                    {
                        "time": _lw_time(all_data_df.index[exit_i]),
                        "position": "belowBar" if is_short_trade else "aboveBar",
                        "color": outcome_color,
                        "shape": "arrowUp" if is_short_trade else "arrowDown",
                        "text": (
                            f"WIN #{int(trade.trade_id)} +{pnl_pct:.2f}%"
                            if is_winner
                            else f"LOSS #{int(trade.trade_id)} {pnl_pct:.2f}%"
                        ),
                    }
                )
            if entry_i in visible_index and exit_i in visible_index:
                trade_segments.append(
                    {
                        "id": int(trade.trade_id),
                        "direction": trade_direction,
                        "entryTime": _lw_time(all_data_df.index[entry_i]),
                        "exitTime": _lw_time(all_data_df.index[exit_i]),
                        "entryPrice": float(trade.entry_price),
                        "exitPrice": float(trade.exit_price),
                        "pnl": pnl_net,
                        "pnlPct": pnl_pct,
                        "winner": is_winner,
                        "color": outcome_color,
                        "exitReason": str(trade.exit_reason),
                        "bars": max(0, exit_i - entry_i),
                    }
                )

    return {
        "strategyId": str(strategy.get("strategy_id", "Strategy")),
        "direction": "short" if is_short_strategy else "long",
        "priceName": _series_label(price_col, primary_prefix),
        "candles": candles,
        "markers": markers,
        "trades": trade_segments,
        "priceOverlays": price_overlays,
        "indicators": indicators[:8],
    }


def render_lightweight_backtest_suite(payload: dict, *, component_key: str):
    """Render the bounded chart workspace inside a single non-scrolling frame."""

    components.html(
        build_chart_suite_html(payload, component_key),
        height=700,
        scrolling=False,
    )


def render_backtest_chart_suite_workspace(backtest_state: dict):
    with st.container(key="chart_suite_back"):
        if st.button("Back to results", key="close_chart_suite"):
            st.session_state.chart_suite_open = False
            st.session_state.pop("chart_suite_backtest_state", None)
            st.session_state.pop("chart_suite_origin_mode", None)
            st.rerun()

    if not backtest_state:
        st.info("No chart data available.")
        return
    strategy = backtest_state["strategy"]
    results_df = backtest_state["results_df"]
    all_data_df = backtest_state["all_data_df"]
    trades_df = backtest_state["trades_df"]
    backtester = load_backtester_module()
    payload = build_backtest_lightweight_payload(all_data_df, trades_df, strategy, results_df, backtester)
    with st.container(key="chart_suite_page"):
        render_lightweight_backtest_suite(
            payload,
            component_key=f"workspace_{str(backtest_state.get('run_id', 'latest')).replace('-', '_')}",
        )


def render_strategy_tutorial():
    with st.expander("Full Strategy JSON Tutorial", expanded=False):
        (
            tab_quick_start,
            tab_schema,
            tab_indicators,
            tab_field_dsl,
            tab_actions,
            tab_runtime_risk,
            tab_examples,
        ) = st.tabs(
            ["Quick Start", "Schema", "Indicators", "Field DSL", "Actions", "Runtime & Risk", "Examples"]
        )

        with tab_quick_start:
            st.markdown(
                """
                Fastest path to a working JSON strategy:
                1. Load a template.
                2. Change only `field_a`, `field_b`, `operator`, and `entry_if` first.
                3. Keep class ids simple: `"1"`, `"2"`, `"3"`.
                4. Add `risk_management` only after the entry logic works.
                5. Add `active_conditions` only when you want scale-ins or runtime exits.

                Core mental model:
                - `comparisons` create boolean signals.
                - classes bundle comparisons.
                - `entry_if` / `pause_if` / `exit_if` consume classes.
                - `risk_management` controls SL / TP.
                - `active_conditions` controls open-trade runtime behavior.
                """
            )
            st.code(
                pretty_json(
                    {
                        "strategy_id": "name_here",
                        "direction": "long",
                        "comparisons": [],
                        "entry_if": [],
                        "pause_if": [],
                        "exit_if": [],
                        "risk_management": {
                            "stop_loss_pct": 3,
                            "max_daily_loss_pct": 4,
                            "max_weekly_loss_pct": 8,
                            "max_monthly_loss_pct": 12,
                            "trailing_tp": {
                                "activate_at_pct": 2,
                                "lock_in_pct": 0,
                                "hard_tp_pct": 8,
                            },
                        },
                    }
                ),
                language="json",
            )

        with tab_schema:
            st.markdown(
                """
                Top-level keys:
                - `strategy_id`
                - `direction`: `long` or `short`
                - `comparisons`
                - `entry_if`
                - `pause_if`
                - `exit_if`
                - `max_trades_per_setup` optional positive integer
                - `risk_management` optional
                - `active_conditions` optional

                `comparisons` fields:
                - `id`: unique integer per comparison
                - `class`: one or more class ids, e.g. `"1"` or `"1, 2"`
                - `field_a` / `field_b`: DSL expressions or numeric values
                - `operator`: one of `==`, `<=`, `>=`, `=!`, `<`, `>`
                - `cross`: `true` if only the first `False -> True` event should count
                - `lookback_tolerance`: optional integer

                Action clauses:
                - `"(1)_true"`
                - `"(2)_true_cross"`
                - `"(1)_true_1-10-ago_min-1"`
                - `"(1, 2)_true_switch"`

                Class rules:
                - every class referenced in `entry_if`, `pause_if`, or `exit_if` must exist in `comparisons.class`
                - if one comparison belongs to multiple classes, write `"1, 2"`, not `"1 2"`

                Optional top-level `risk_management`:
                - `risk_management.stop_loss_pct`
                - `risk_management.take_profit_pct`
                - `risk_management.max_daily_loss_pct`
                - `risk_management.max_weekly_loss_pct`
                - `risk_management.max_monthly_loss_pct`
                - `risk_management.trailing_tp.activate_at_pct`
                - `risk_management.trailing_tp.lock_in_pct`
                - `risk_management.trailing_tp.hard_tp_pct`

                Runtime logic:
                - `active_conditions.buy_if_all`
                - `active_conditions.buy_if_any`
                - `active_conditions.exit_if_all`
                - `active_conditions.exit_if_any`
                """
            )

        with tab_indicators:
            st.markdown(
                """
                Implemented indicator set in the current engine:

                Base OHLCV columns:
                - `open`
                - `high`
                - `low`
                - `close`
                - `volume`

                Indicators that require a lookback:
                - `sma`
                - `ema`
                - `rsi`
                - `bollingerupper`
                - `bollingermid`
                - `bollingerlower`
                - `bollingerwidth`

                Indicators without a lookback:
                - `macdline`
                - `macdsignal`
                - `macdhist`

                Optional suffix:
                - `_kalman`

                Valid examples:
                - `(15m_GC=F_close)`
                - `(15m_GC=F_close_kalman)`
                - `(15m_GC=F_ema-21)`
                - `(15m_GC=F_ema-21_kalman)`
                - `(15m_GC=F_macdline)`
                - `(15m_GC=F_macdline_kalman)`
                """
            )

        with tab_field_dsl:
            st.markdown(
                """
                Use field expressions to turn columns into numbers.

                Atomic field examples:
                - `(15m_GC=F_close)`
                - `(15m_GC=F_rsi-14)`
                - `(15m_GC=F_ema-9)`
                - `(15m_GC=F_bollingerupper-20)`
                - `(15m_GC=F_macdhist)`

                Shift syntax:
                - `(15m_GC=F_rsi-14)_10-10-ago`
                - `(15m_GC=F_rsi-14)_1-10-ago.mean`
                - `(15m_GC=F_rsi-14)_1-10-ago.min`
                - `(15m_GC=F_close)_all.max` uses all previous rows
                - `(15m_GC=F_close)_all.max%-5` uses the top 5% threshold of all previous rows

                Reducers and transforms:
                - `.std`
                - `.mean`
                - `.max`
                - `.min`
                - `.change`
                - `.pct_change`
                - `.abs`

                Complex arithmetic:
                - `[(15m_GC=F_ema-9) - (15m_GC=F_ema-21)].abs`
                - `[(15m_GC=F_close) / (15m_GC=F_sma-50)]`
                - `[(15m_GC=F_macdline) - (15m_GC=F_macdsignal)]`

                Practical rules:
                - lookback indicators should use `-n`, e.g. `rsi-14`
                - range shifts like `_1-10-ago` need a reducer unless `n == z`
                - wrap raw dataframe fields in `()`
                - wrap complex math in `[]`
                """
            )

        with tab_actions:
            st.markdown(
                """
                Action system:
                - `comparisons` produce boolean signals.
                - classes AND comparisons together inside the same class.
                - `entry_if`, `pause_if`, and `exit_if` decide what to do with those classes.

                Action clause examples:
                - `"(1)_true"`: class 1 must be true now
                - `"(2)_true_cross"`: only the first true event counts
                - `"(1)_true_1-10-ago_min-1"`: class 1 was true at least once in the last 10 bars
                - `"(1, 2)_true_switch"`: classes 1 and 2 true, but must reset before re-triggering

                Grouping behavior:
                - `["(1)_true", "(2)_true"]` means OR across items
                - `[["(1)_true", "(2)_true"], ["(3)_true"]]` means OR of AND-groups
                - `"clause_a && clause_b"` also works as one AND-group

                Comparison-level controls:
                - `cross: true` for single-event triggers
                - `lookback_tolerance: n` to keep a recent true signal alive briefly
                """
            )

        with tab_runtime_risk:
            st.markdown(
                """
                Runtime fields for `active_conditions`:
                - `rt_equity`
                - `rt_cash`
                - `rt_used_margin`
                - `rt_free_margin`
                - `rt_margin_level`
                - `rt_open_trades`
                - `rt_open_pnl`
                - `rt_realized_pnl`
                - `rt_avg_entry_price`
                - `rt_bars_since_setup_entry`
                - `rt_setup_active`
                - `rt_setup_entry_index`

                `active_conditions` examples:
                - `rt_setup_active == true`
                - `rt_bars_since_setup_entry <= 24`
                - `(15m_GC=F_close) <= rt_avg_entry_price - 5`

                `risk_management` examples:
                - `stop_loss_pct: 3`
                - `take_profit_pct: 6`
                - `max_daily_loss_pct: 4`
                - `max_weekly_loss_pct: 8`
                - `max_monthly_loss_pct: 12`
                - `trailing_tp.activate_at_pct: 2`
                - `trailing_tp.lock_in_pct: 0`
                - `trailing_tp.hard_tp_pct: 8`

                `max_trades_per_setup` raises or lowers the per-setup entry cap
                only when the strategy deliberately imposes one. If omitted,
                there is no engine-level count ceiling. Equity, margin, sizing,
                and risk limits still apply.

                Use `risk_management` for per-strategy SL / TP.
                The daily / weekly / monthly loss guards close open trades and block new entries until the next period.
                Use `active_conditions` for open-trade logic like scaling in or exiting while a setup is active.
                """
            )

        with tab_examples:
            st.markdown("First working RSI recovery:")
            st.code(pretty_json(STRATEGY_TEMPLATES["RSI Recovery"]), language="json")

            st.markdown("Same idea, but with strategy-level risk management:")
            st.code(pretty_json(STRATEGY_TEMPLATES["Risk-Managed Recovery"]), language="json")

            st.markdown("Open-trade runtime logic for scale-ins:")
            st.code(pretty_json(STRATEGY_TEMPLATES["Scale-In Pullback"]), language="json")


def render_natural_language_tutorial():
    with st.expander("Natural Language Tutorial", expanded=False):
        tab_one_minute, tab_prompting, tab_week_plan, tab_examples, tab_retry = st.tabs(
            ["1-Minute Start", "Prompt Patterns", "1-Week Path", "Examples", "Retry"]
        )

        with tab_one_minute:
            st.markdown(
                """
                If you want a first usable strategy in under a minute, describe only five things:
                1. direction
                2. setup
                3. trigger
                4. risk
                5. optional runtime behavior

                Fill-in template:
                - `Go long when ...`
                - `Enter when ...`
                - `Use stop loss at ...`
                - `Use take profit at ... or trailing take profit activating at ...`
                - `Optionally set max daily / weekly / monthly loss at ...`
                - `Optionally scale in / exit if ...`
                """
            )
            st.code(
                "Go long when RSI goes below 30 and buy when it crosses back above 30. "
                "Use stop loss at 3 percent, trailing take profit activating at 2 percent, "
                "and max daily loss at 4 percent.",
                language="text",
            )

        with tab_prompting:
            st.markdown(
                """
                Best prompt pattern:
                - state direction first
                - name the exact indicator
                - give the threshold
                - define the trigger precisely
                - define risk in percentages or points
                - add session or period loss guards if you want kill-switch behavior
                - add runtime rules only if you really need them

                Weak:
                - `make me a good trend strategy`

                Strong:
                - `Go long when price is above the 50 SMA and RSI is at least 55. Enter on the first close after EMA 9 crosses above EMA 21. Use stop loss at 3 percent, take profit at 6 percent, and max daily loss at 4 percent.`

                Strong with runtime logic:
                - `Go long on an EMA 9 above EMA 21 cross. After entry, allow one additional buy within 20 bars if price drops 5 points below average entry price.`
                """
            )

        with tab_week_plan:
            st.markdown(
                """
                A realistic one-week progression:
                - Day 1: learn to write one clean entry trigger and one risk rule.
                - Day 2: compare RSI, EMA, and SMA prompts and see how the JSON changes.
                - Day 3: ask for `take_profit_pct`, `trailing_tp`, and period loss guards deliberately and compare trade behavior.
                - Day 4: add one `exit_if` idea like momentum failure or trend break.
                - Day 5: add one `active_conditions` idea such as scale-in or runtime exit.
                - Day 6: switch to JSON mode and inspect the exact generated structure.
                - Day 7: edit the JSON manually and use NL only for ideation and fast iteration.

                If you do that, NL stops feeling like magic and starts feeling like a fast strategy-spec tool.
                """
            )

        with tab_examples:
            st.markdown("Beginner:")
            st.code(
                "Go long when RSI goes below 30 and buy when it crosses back above 30. "
                "Use stop loss at 3 percent, take profit at 6 percent, and max daily loss at 4 percent.",
                language="text",
            )

            st.markdown("Intermediate:")
            st.code(
                "Go long when close is above SMA 50 and RSI is at least 55. "
                "Enter on the first EMA 9 above EMA 21 cross. "
                "Use stop loss at 3 percent, trailing take profit activating at 2 percent with break-even lock, "
                "and max weekly loss at 8 percent.",
                language="text",
            )

            st.markdown("Advanced:")
            st.code(
                "Go long on an EMA 9 above EMA 21 cross. "
                "After entry, allow one additional buy within 24 bars if price falls 5 points below average entry price. "
                "Exit if setup momentum fails. Use stop loss at 2.5 percent, hard take profit at 8 percent, "
                "max daily loss at 4 percent, and max monthly loss at 12 percent.",
                language="text",
            )

        with tab_retry:
            st.markdown(
                """
                Use the retry panel when the first strategy is close but wrong.

                Good retry messages:
                - `the user was not happy with the strategy because it entered too often`
                - `the user was not happy with the strategy because the stop loss was too wide`
                - `the user was not happy with the strategy because it should use RSI recovery, not RSI below 30 only`

                Best practice:
                - criticize one thing at a time
                - be specific about entry, exit, or risk
                - keep the original prompt broad, and the retry message corrective
                """
            )


def render_strategy_editor() -> str:
    editor_version = st.session_state.strategy_json_version
    ace_widget_key = f"strategy_json_editor_{editor_version}"
    fallback_widget_key = f"strategy_json_fallback_{editor_version}"

    active_project = _active_dsl_project()
    st.subheader(str(active_project.get("title", "Strategy")) if active_project else "Strategy")
    clear_col, select_col, settings_col = st.columns([0.18, 0.18, 0.64])
    with clear_col:
        if st.button(
            "Clear All",
            key="dsl_editor_clear_all",
            width="content",
            disabled=not bool(st.session_state.strategy_json_text),
        ):
            replace_strategy_editor_text("")
            st.rerun()
    with select_col:
        select_all_requested = st.button(
            "Select All",
            key="dsl_editor_select_all",
            width="content",
            disabled=not bool(st.session_state.strategy_json_text),
        )
    with settings_col:
        with st.popover("Editor settings"):
            template_name = st.selectbox(
                "Template",
                options=list(STRATEGY_TEMPLATES.keys()),
                key="selected_template",
            )
            if st.button("Load template", key="dsl_load_template", use_container_width=True):
                load_template_into_state(template_name)
                st.rerun()
            st.selectbox(
                "Theme",
                options=list(EDITOR_THEMES.keys()),
                key="selected_editor_theme",
            )
    selected_theme = st.session_state.selected_editor_theme
    theme_config = EDITOR_THEMES[selected_theme]

    ace_editor = get_ace_editor()
    if ace_editor is not None:
        editor_value = ace_editor(
            value=st.session_state.strategy_json_text,
            language="json",
            theme=theme_config["ace"],
            key=ace_widget_key,
            keybinding="vscode",
            font_size=14,
            tab_size=2,
            show_gutter=True,
            show_print_margin=False,
            wrap=True,
            auto_update=True,
            min_lines=28,
            height=520,
        )
        if editor_value is not None:
            st.session_state.strategy_json_text = editor_value
        if select_all_requested:
            components.html(
                """
                <script>
                function selectEditorContents() {
                  const parentDoc = window.parent.document;
                  const documents = [parentDoc];
                  parentDoc.querySelectorAll("iframe").forEach((frame) => {
                    try { if (frame.contentDocument) documents.push(frame.contentDocument); } catch (_) {}
                  });
                  for (const doc of documents) {
                    const aceNode = doc.querySelector(".ace_editor");
                    if (aceNode && aceNode.env && aceNode.env.editor) {
                      aceNode.env.editor.focus();
                      aceNode.env.editor.selectAll();
                      return true;
                    }
                  }
                  return false;
                }
                let attempts = 0;
                const timer = setInterval(() => {
                  attempts += 1;
                  if (selectEditorContents() || attempts >= 20) clearInterval(timer);
                }, 50);
                </script>
                """,
                height=0,
            )
        return st.session_state.strategy_json_text

    st.warning(
        "`streamlit-ace` is unavailable in the current Streamlit runtime. "
        f"Interpreter: `{sys.executable}`. Restart with "
        "`python -m streamlit run frontend.py` to use the same Python environment."
    )
    editor_value = st.text_area(
        "Strategy JSON",
        value=st.session_state.strategy_json_text,
        height=520,
        key=fallback_widget_key,
    )
    st.session_state.strategy_json_text = editor_value
    if select_all_requested:
        components.html(
            """
            <script>
            const textareas = window.parent.document.querySelectorAll('[data-testid="stTextArea"] textarea');
            const textarea = textareas[textareas.length - 1];
            if (textarea) { textarea.focus(); textarea.select(); }
            </script>
            """,
            height=0,
        )
    return editor_value


def render_litescript_editor() -> str:
    """Render the concise source editor without a reconnect-fragile iframe."""

    editor_version = st.session_state.litescript_version
    widget_key = f"litescript_source_{editor_version}"
    active_project = _active_litescript_project()

    st.markdown("<div class='pq-section-title'>LiteScript</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='pq-section-subtitle'>Write the exact rules you want to test, then run them against historical data.</div>",
        unsafe_allow_html=True,
    )
    st.subheader(
        str(active_project.get("title", "LiteScript"))
        if active_project else "LiteScript"
    )

    clear_col, select_col, example_col, spacer_col = st.columns(
        [0.15, 0.15, 0.28, 0.42]
    )
    with clear_col:
        if st.button(
            "Clear All",
            key="litescript_editor_clear_all",
            width="content",
            disabled=not bool(st.session_state.litescript_text),
        ):
            replace_litescript_editor_text("")
            st.rerun()
    with select_col:
        select_all_requested = st.button(
            "Select All",
            key="litescript_editor_select_all",
            width="content",
            disabled=not bool(st.session_state.litescript_text),
        )
    with example_col:
        if st.button(
            "Load first example",
            key="litescript_load_default",
            width="content",
        ):
            replace_litescript_editor_text(DEFAULT_LITESCRIPT)
            st.rerun()
    with spacer_col:
        st.caption("Saved to this project when the editor is applied or a backtest runs.")

    # streamlit-ace is an iframe component.  When a long calculation or a Cloud
    # Run reconnect occurs its iframe can remain stale and grey even though the
    # parent app recovered.  The native widget reconnects with the Streamlit
    # session and keeps the source editable after a backtest or re-authentication.
    editor_value = st.text_area(
        "LiteScript source",
        value=st.session_state.litescript_text,
        height=520,
        key=widget_key,
        label_visibility="collapsed",
    )
    if editor_value != st.session_state.litescript_text:
        st.session_state.litescript_compiled_strategy = None
    st.session_state.litescript_text = editor_value
    if select_all_requested:
        components.html(
            """
            <script>
            const textareas = window.parent.document.querySelectorAll('[data-testid="stTextArea"] textarea');
            const textarea = textareas[textareas.length - 1];
            if (textarea) { textarea.focus(); textarea.select(); }
            </script>
            """,
            height=0,
        )

    _save_active_litescript_project()
    return st.session_state.litescript_text


def render_litescript_compiler_panel(source: str) -> None:
    """Expose translation and learning help without executing market data."""

    with st.container(border=True):
        st.subheader("Check before you run")
        st.caption(
            "Compile preview checks names, syntax, and rule structure. It does not "
            "fetch data or consume an AI prompt."
        )
        if st.button(
            "Compile preview",
            key="litescript_compile_preview",
            type="secondary",
            use_container_width=True,
        ):
            try:
                compiled = compile_litescript(source, validate=True)
            except QuantScriptError as exc:
                st.session_state.litescript_compiled_strategy = None
                st.error(str(exc))
            except Exception as exc:
                st.session_state.litescript_compiled_strategy = None
                st.error(f"LiteScript validation failed: {exc}")
            else:
                st.session_state.litescript_compiled_strategy = compiled
                _save_active_litescript_project()
                st.success("Valid LiteScript. Ready to backtest.")

        st.divider()
        st.markdown("**Need one syntax answer?**")
        st.caption(
            "Learn LiteScript starts with a complete working script, then teaches "
            "each line through editable exercises and a full reference."
        )
        if st.button(
            "Learn LiteScript",
            key="litescript_open_academy",
            use_container_width=True,
        ):
            st.session_state.pending_workspace_mode = "LiteScript Academy"
            st.session_state.litescript_education_scroll_to_top = True
            st.rerun()

        st.divider()
        st.markdown("**Core pattern**")
        st.code(
            "row = rsi(btcusd, 1h)\n"
            "condition = row < 30\n"
            "entry = condition\n"
            "stop_loss = 4%",
            language="python",
        )


def render_dsl_copilot(current_code: str):
    with st.container(border=True):
        input_widget_key = f"dsl_copilot_input_widget_{st.session_state.dsl_copilot_input_version}"

        st.subheader("Quant Script Assistant")
        st.caption("Ask for any change.")

        header_left, header_right = st.columns([1.15, 0.85])
        with header_left:
            with st.popover("Model settings"):
                st.selectbox(
                    "Model",
                    options=list(LLM_MODEL_OPTIONS.keys()),
                    key="selected_llm_model",
                )
                st.selectbox(
                    "Reasoning",
                    options=list(REASONING_EFFORT_OPTIONS.keys()),
                    key="selected_reasoning_effort",
                )
                st.selectbox(
                    "Capabilities",
                    options=list(CAPABILITY_MODE_LABELS),
                    format_func=lambda value: CAPABILITY_MODE_LABELS[value],
                    key="strategy_capability_mode",
                    help=(
                        "Normal preserves the compact DSL. Advanced functions adds named "
                        "price-action features. Portfolio mode additionally adds named books, "
                        "order groups, causal portfolio state, and coordinated multi-asset orders."
                    ),
                )
        with header_right:
            if st.button("Clear Chat", use_container_width=True, key="dsl_copilot_clear_chat"):
                clear_dsl_copilot_state()
                st.rerun()

        for idx, message in enumerate(st.session_state.dsl_copilot_messages):
            role = "assistant" if message["role"] == "assistant" else "user"
            avatar = ai_chat_avatar() if role == "assistant" else user_chat_avatar()
            with st.chat_message(role, avatar=avatar):
                st.markdown(message["content"])
                change_summary = str(message.get("change_summary", "")).strip()
                if change_summary:
                    st.caption(change_summary)
                updated_code = str(message.get("updated_code", "")).strip()
                replacements = message.get("replacements", [])
                replacements = replacements if isinstance(replacements, list) else []
                if replacements:
                    with st.expander("Proposed changes", expanded=True):
                        for replacement_index, replacement in enumerate(replacements, start=1):
                            if len(replacements) > 1:
                                st.caption(f"Change {replacement_index}")
                            st.markdown("**Remove**")
                            st.code(str(replacement.get("old_code", "")), language="json")
                            st.markdown("**Replace with**")
                            st.code(str(replacement.get("new_code", "")), language="json")
                    if st.button(
                        "Apply Changes",
                        use_container_width=True,
                        key=f"dsl_copilot_apply_patch_{idx}",
                    ):
                        try:
                            patched_code = apply_dsl_replacements(
                                st.session_state.strategy_json_text,
                                replacements,
                            )
                            replace_strategy_editor_text(patched_code)
                            _save_active_dsl_project()
                            st.rerun()
                        except (TypeError, ValueError, json.JSONDecodeError) as exc:
                            st.error(str(exc))
                if updated_code:
                    with st.expander("Proposed Strategy JSON", expanded=False):
                        st.code(updated_code, language="json")
                    if st.button(
                        "Apply Proposed Code",
                        use_container_width=True,
                        key=f"dsl_copilot_apply_{idx}",
                    ):
                        replace_strategy_editor_text(updated_code)
                        st.rerun()

        st.text_area(
            "Copilot Chat",
            height=140,
            key=input_widget_key,
            placeholder="Ask for any change...",
        )

        if st.button("Send To Copilot", type="primary", use_container_width=True, key="dsl_copilot_send"):
            user_message = str(st.session_state.get(input_widget_key, "")).strip()
            if not user_message:
                st.warning("Enter a message for the DSL copilot.")
            else:
                st.session_state.dsl_copilot_messages.append(
                    {
                        "role": "user",
                        "content": user_message,
                    }
                )
                with st.spinner("DSL copilot is reviewing the current strategy..."):
                    assistant_response = dsl_editor_assistant.request_dsl_editor_assistant(
                        current_code=current_code,
                        conversation=st.session_state.dsl_copilot_messages,
                        model_name=st.session_state.selected_llm_model,
                        reasoning_effort=st.session_state.selected_reasoning_effort,
                        capability_mode=str(
                            st.session_state.get("strategy_capability_mode", CAPABILITY_NORMAL)
                        ),
                    )
                st.session_state.dsl_copilot_messages.append(
                    {
                        "role": "assistant",
                        "content": assistant_response["reply_markdown"],
                        "change_summary": assistant_response["change_summary"],
                        "edit_mode": assistant_response["edit_mode"],
                        "replacements": assistant_response["replacements"],
                        "updated_code": assistant_response["updated_code"],
                    }
                )
                st.session_state.dsl_copilot_input_version += 1
                _save_active_dsl_project()
                st.rerun()


def render_prompt_editor() -> str:
    selected_theme = st.session_state.selected_prompt_theme
    theme_config = EDITOR_THEMES[selected_theme]

    with st.container(border=True):
        st.subheader("Natural Language Prompt")
        st.caption(
            "Describe the strategy in plain English. The same theme selector used here also "
            f"styles the retry panel. Current theme: `{selected_theme}`."
        )

        ace_editor = get_ace_editor()
        if ace_editor is not None:
            editor_value = ace_editor(
                value=st.session_state.user_prompt_text,
                placeholder="Describe your strategy here...",
                language="markdown",
                theme=theme_config["ace"],
                key="user_prompt_editor",
                keybinding="vscode",
                font_size=14,
                tab_size=2,
                show_gutter=False,
                show_print_margin=False,
                wrap=True,
                auto_update=True,
                min_lines=12,
                height=220,
            )
            if editor_value is not None:
                st.session_state.user_prompt_text = editor_value
            return st.session_state.user_prompt_text

        st.warning(
            "`streamlit-ace` is unavailable in the current Streamlit runtime. "
            f"Interpreter: `{sys.executable}`. Restart with "
            "`python -m streamlit run frontend.py` to use the same Python environment."
        )
        editor_value = st.text_area(
            "Strategy Description",
            value=st.session_state.user_prompt_text,
            height=220,
            key="user_prompt_fallback",
        )
        st.session_state.user_prompt_text = editor_value
        return editor_value


def render_retry_panel() -> bool:
    selected_theme = st.session_state.selected_prompt_theme
    theme_config = EDITOR_THEMES[selected_theme]

    with st.container(border=True):
        st.subheader('Retry With Message')
        st.caption(
            'Add a short correction and regenerate from the current prompt. '
            'The API receives your original prompt plus: '
            '`The user was not happy with the strategy because: ...` '
            f'and the last {MAX_STRATEGY_ITERATION_MEMORY} strategy iterations.'
        )
        memory_count = len(_strategy_memory_items())
        memory_col, clear_col = st.columns([0.7, 0.3])
        with memory_col:
            st.caption(f"Remembered iterations: `{memory_count}/{MAX_STRATEGY_ITERATION_MEMORY}`")
        with clear_col:
            if st.button("Clear Memory", use_container_width=True, key="clear_strategy_iteration_memory"):
                clear_strategy_iteration_memory()
                st.rerun()

        ace_editor = get_ace_editor()
        if ace_editor is not None:
            editor_value = ace_editor(
                value=st.session_state.retry_feedback_text,
                placeholder="Example: it entered too often and the stop loss was too wide",
                language="markdown",
                theme=theme_config["ace"],
                key="retry_feedback_editor",
                keybinding="vscode",
                font_size=14,
                tab_size=2,
                show_gutter=False,
                show_print_margin=False,
                wrap=True,
                auto_update=True,
                min_lines=8,
                height=150,
            )
            if editor_value is not None:
                st.session_state.retry_feedback_text = editor_value
        else:
            editor_value = st.text_area(
                "Retry Message",
                value=st.session_state.retry_feedback_text,
                height=150,
                key="retry_feedback_fallback",
            )
            st.session_state.retry_feedback_text = editor_value

        return st.button("Retry Strategy", use_container_width=True, key="retry_strategy_button")


def current_evaluation_config() -> dict:
    return normalize_evaluation_config(
        calibration_enabled=bool(st.session_state.get("calibration_enabled", True)),
        calibration_percent=int(
            st.session_state.get(
                "calibration_percent",
                DEFAULT_CALIBRATION_PERCENT,
            )
        ),
        test_window=tuple(
            st.session_state.get("test_window_percent", DEFAULT_TEST_WINDOW)
        ),
    )


def reset_evaluation_config() -> None:
    st.session_state.calibration_enabled = True
    st.session_state.calibration_percent = DEFAULT_CALIBRATION_PERCENT
    st.session_state.test_window_percent = DEFAULT_TEST_WINDOW


def render_evaluation_controls(prefix: str) -> None:
    calibration_enabled = st.toggle(
        "Use adaptive calibration period",
        key="calibration_enabled",
        help=(
            "Blocks entries during an initial part of the fetched history while causal "
            "event counters and adaptive statistics accumulate observations."
        ),
    )
    calibration_percent = st.slider(
        "Calibration history",
        min_value=MIN_CALIBRATION_PERCENT,
        max_value=MAX_CALIBRATION_PERCENT,
        step=1,
        key="calibration_percent",
        disabled=not calibration_enabled,
        format="%d%%",
    )
    if calibration_enabled:
        st.caption(
            f"Entries are paused through the first {calibration_percent}% while every "
            "causal feature continues updating. No LLM or hidden model is trained."
        )
    else:
        st.caption("No external calibration pause will be added.")

    test_window = st.slider(
        "Walk-forward test window",
        min_value=MIN_TEST_WINDOW_PERCENT,
        max_value=MAX_TEST_WINDOW_PERCENT,
        step=1,
        key="test_window_percent",
        format="%d%%",
    )
    st.caption(
        f"Test rows: {int(test_window[0])}% → {int(test_window[1])}%. Full history is "
        "fetched and compiled first; rows outside this window are omitted only afterward."
    )
    if calibration_enabled and int(test_window[0]) <= int(calibration_percent):
        if int(test_window[1]) <= int(calibration_percent):
            st.warning("The selected window is entirely inside calibration, so entries will remain paused.")
        else:
            st.caption("The part of this window that overlaps calibration will remain entry-paused.")

    st.button(
        "Reset data window",
        key=f"{prefix}_reset_evaluation",
        use_container_width=True,
        disabled=bool(
            calibration_enabled
            and int(calibration_percent) == DEFAULT_CALIBRATION_PERCENT
            and tuple(int(value) for value in test_window) == DEFAULT_TEST_WINDOW
        ),
        on_click=reset_evaluation_config,
    )


def _research_result_state(
    result,
    *,
    narration: dict | None = None,
    narration_error: str = "",
) -> dict:
    state = {
        "answer": result.answer,
        "research": copy.deepcopy(result.research),
        "rows": int(len(result.compiled_frame)),
        "studies": [
            {
                "id": study["id"],
                "anchor": study["anchor"],
                "event_count": study["event_count"],
                "baseline_count": study["baseline_count"],
                "horizon": study["horizon"],
                "events": study["events"].copy(),
                "observations": study["observations"].copy(),
                "baseline_observations": study["baseline_observations"].copy(),
                "summary": study["summary"].copy(),
                "survival": study["survival"].copy(),
            }
            for study in result.studies
        ],
        "contrasts": [
            {
                "id": contrast["id"],
                "left_study": contrast["left_study"],
                "right_study": contrast["right_study"],
                "left_event_count": contrast["left_event_count"],
                "right_event_count": contrast["right_event_count"],
                "summary": contrast["summary"].copy(),
            }
            for contrast in getattr(result, "contrasts", [])
        ],
    }
    if isinstance(narration, dict):
        state["narration"] = copy.deepcopy(narration)
    if narration_error:
        state["narration_error"] = str(narration_error)
    return state


def _render_research_result(result_state: dict, message_key: str) -> None:
    answer = str(result_state.get("answer", "")).strip()
    narration = result_state.get("narration")
    if isinstance(narration, dict):
        st.markdown(narration_markdown(narration))
    else:
        st.markdown(
            "The one-sentence historical summary was unavailable; the deterministic "
            "audit remains available below."
        )
    narration_error = str(result_state.get("narration_error", "")).strip()
    if answer:
        with st.expander("Deterministic statistical audit", expanded=False):
            st.markdown(answer)
            if narration_error:
                st.caption(f"Summary error: {narration_error}")
    research = result_state.get("research")
    if isinstance(research, dict):
        with st.expander("Research DSL · exact definition", expanded=False):
            st.code(pretty_json(research), language="json")
            st.download_button(
                "Download DSL",
                data=pretty_json(research).encode("utf-8"),
                file_name=f"{research.get('research_id', 'research')}.json",
                mime="application/json",
                key=f"research_dsl_download_{message_key}",
            )
    for study_index, study in enumerate(result_state.get("studies", [])):
        with st.expander(
            f"Evidence · {study.get('id', 'study')} · {study.get('event_count', 0)} events",
            expanded=False,
        ):
            metric_columns = st.columns(3)
            metric_columns[0].metric("Event observations", int(study.get("event_count", 0)))
            metric_columns[1].metric("Baseline dates", int(study.get("baseline_count", 0)))
            metric_columns[2].metric("Maximum horizon", f"{int(study.get('horizon', 0))} bars")
            summary = study.get("summary")
            if isinstance(summary, pd.DataFrame) and not summary.empty:
                st.markdown("**Statistical summary**")
                _render_safe_dataframe(summary)
            survival = study.get("survival")
            if isinstance(survival, pd.DataFrame) and not survival.empty:
                st.markdown("**Time-to-event survival table**")
                _render_safe_dataframe(survival)
            events = study.get("events")
            if isinstance(events, pd.DataFrame) and not events.empty:
                st.markdown("**Event timestamps and causal context**")
                _render_safe_dataframe(events, max_rows=250)
                st.download_button(
                    "Download events CSV",
                    data=events.to_csv(index=False).encode("utf-8"),
                    file_name=f"{study.get('id', 'study')}_events.csv",
                    mime="text/csv",
                    key=f"research_events_download_{message_key}_{study_index}",
                )
            observations = study.get("observations")
            if isinstance(observations, pd.DataFrame) and not observations.empty:
                st.markdown("**Collected outcomes**")
                _render_safe_dataframe(observations, max_rows=250)
                st.download_button(
                    "Download observations CSV",
                    data=observations.to_csv(index=False).encode("utf-8"),
                    file_name=f"{study.get('id', 'study')}_observations.csv",
                    mime="text/csv",
                    key=f"research_observations_download_{message_key}_{study_index}",
                )
    for contrast in result_state.get("contrasts", []):
        with st.expander(
            f"Contrast · {contrast.get('id', 'comparison')}",
            expanded=False,
        ):
            st.caption(
                f"{contrast.get('left_study', 'left')} "
                f"({int(contrast.get('left_event_count', 0))} events) versus "
                f"{contrast.get('right_study', 'right')} "
                f"({int(contrast.get('right_event_count', 0))} events)"
            )
            summary = contrast.get("summary")
            if isinstance(summary, pd.DataFrame) and not summary.empty:
                _render_safe_dataframe(summary)


def _process_pending_research() -> None:
    prompt = str(st.session_state.get("pending_research_message", "")).strip()
    if not prompt:
        return
    st.session_state.pending_research_message = ""
    generated = None
    status = st.status("Answering from market history…", expanded=False)
    try:
        status.write("Translating the question into deterministic Research DSL.")
        backtester = load_backtester_module()
        generated = request_research(
            backtester,
            prompt,
            st.session_state.selected_llm_model,
            st.session_state.selected_reasoning_effort,
        )
        status.write("Finding causal events and collecting forward observations.")
        market_data_fetcher = market_data_router.market_data_fetcher_for_access_tier(
            backtester,
            _current_access_tier(),
        )
        result, generated, was_repaired = run_research_with_repair(
            backtester,
            generated,
            prompt,
            st.session_state.selected_llm_model,
            st.session_state.selected_reasoning_effort,
            runner=lambda payload: run_research(
                payload,
                fetcher=market_data_fetcher,
            ),
        )
        if was_repaired:
            status.write("Repaired one invalid DSL detail automatically and reran the study.")
        status.write("Independently reading the executed DSL and results.")
        narration = None
        narration_error = ""
        try:
            narration = request_research_explanation(backtester, result)
        except Exception as exc:
            narration_error = str(exc)
        append_research_message(
            "assistant",
            "",
            research_result=_research_result_state(
                result,
                narration=narration,
                narration_error=narration_error,
            ),
        )
        status.update(label="Research complete", state="complete", expanded=False)
    except ResearchSafetyError as exc:
        append_research_message(
            "assistant",
            f"**Request blocked**\n\n{exc}",
        )
        status.update(label="Question blocked", state="error", expanded=False)
    except market_data_router.MarketDataAccessError as exc:
        append_research_message(
            "assistant",
            f"**Market data unavailable**\n\n{exc}",
        )
        status.update(label="Market data unavailable", state="error", expanded=False)
    except Exception as exc:
        failure_details = {}
        if isinstance(generated, dict) and isinstance(generated.get("research_dsl"), dict):
            failure_details["research_dsl"] = copy.deepcopy(generated["research_dsl"])
        append_research_message(
            "assistant",
            (
                "**Research failed**\n\n"
                "The question could not be compiled or measured as written. "
                f"Technical detail: `{exc}`"
            ),
            **failure_details,
        )
        status.update(label="Research failed", state="error", expanded=True)


def render_research_workspace() -> None:
    _process_pending_research()
    chat = _active_research_chat()
    with st.container(key="nl_chat_model_bar"):
        with st.popover("Research model", use_container_width=True):
            selected_model = st.selectbox(
                "Model",
                options=list(LLM_MODEL_OPTIONS.keys()),
                key="selected_llm_model",
            )
            st.caption(LLM_MODEL_OPTIONS[selected_model])
            selected_reasoning = st.selectbox(
                "Reasoning",
                options=list(REASONING_EFFORT_OPTIONS.keys()),
                key="selected_reasoning_effort",
            )
            st.caption(REASONING_EFFORT_OPTIONS[selected_reasoning])
            st.caption(
                "The model writes Research DSL. Numerical answers come from the deterministic engine."
            )

    with st.container(
        key=f"research_chat_history_{chat['id']}",
        border=False,
    ):
        messages = chat.get("messages", [])
        if not messages:
            with st.chat_message("assistant", avatar=ai_chat_avatar()):
                st.markdown(
                    "**Ask a market question, not for a strategy.**  \n"
                    "For example: *What usually happens to AAPL volatility after the "
                    "60-day return correlation between NVDA and TSM falls below zero?* "
                    "The answer appears first; its exact Research DSL and observations stay expandable."
                )
        for message_index, message in enumerate(messages):
            if not isinstance(message, dict):
                continue
            role = "assistant" if message.get("role") == "assistant" else "user"
            avatar = ai_chat_avatar() if role == "assistant" else user_chat_avatar()
            with st.chat_message(role, avatar=avatar):
                content = str(message.get("content", "")).strip()
                if content:
                    st.markdown(content)
                result_state = message.get("research_result")
                if isinstance(result_state, dict):
                    _render_research_result(
                        result_state,
                        f"{chat['id']}_{message_index}",
                    )
    prompt = st.chat_input(
        "Ask what happened before, during, or after a market event",
        key=f"research_chat_input_{chat['id']}",
    )
    if prompt and str(prompt).strip():
        prompt = str(prompt).strip()
        compiler_prompt = build_research_followup_prompt(
            prompt,
            list(chat.get("messages", [])),
        )
        append_research_message("user", prompt)
        st.session_state.pending_research_message = compiler_prompt
        st.rerun()


def _queue_saved_backtest_restore(summary: dict) -> bool:
    strategy = summary.get("strategy")
    if not isinstance(strategy, dict):
        return False
    st.session_state.pending_saved_backtest_restore = {
        "run_id": str(summary.get("run_id", "") or "saved"),
        "summary": copy.deepcopy(summary),
    }
    return True


def render_saved_backtest_summary(summary: dict, *, key: str) -> None:
    metrics = summary.get("metrics")
    if not isinstance(metrics, dict):
        return

    st.caption("Saved backtest result")
    return_value = metrics.get("total_return_pct")
    drawdown_value = metrics.get("max_drawdown_pct")
    trades_value = metrics.get("total_trades")
    metric_columns = st.columns(3)
    metric_columns[0].metric(
        "Return",
        f"{float(return_value):.2f}%" if return_value is not None else "n/a",
    )
    metric_columns[1].metric(
        "Drawdown",
        f"{float(drawdown_value):.2f}%" if drawdown_value is not None else "n/a",
    )
    metric_columns[2].metric(
        "Trades",
        str(int(trades_value)) if trades_value is not None else "n/a",
    )
    st.caption(
        "PocketQuant restored this compact result from Google Cloud. The saved rule "
        "definition can rebuild its charts and candle-level audit without another AI request."
    )
    if st.button(
        "Restore full result and Chart Suite",
        key=f"restore_saved_backtest_{key}",
        type="primary",
        use_container_width=True,
    ):
        if _queue_saved_backtest_restore(summary):
            st.rerun()
        st.error("This older result does not contain a restorable rule definition.")


def _queue_natural_language_prompt(prompt: str) -> None:
    cleaned = str(prompt or "").strip()
    if not cleaned:
        return
    st.session_state.user_prompt_text = build_nl_chat_prompt(cleaned)
    st.session_state.pending_nl_chat_message = cleaned
    append_nl_chat_message("user", cleaned)
    _active_nl_chat()["active_request"] = {
        "prompt": cleaned,
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _autosave_cloud_workspace()
    st.rerun()


def _finish_natural_language_request() -> None:
    """Clear a queued request only after it produced a result or visible failure."""

    chat = _active_nl_chat()
    chat.pop("active_request", None)
    st.session_state.pending_nl_chat_message = ""


def _finish_backtest_action(action: str) -> None:
    if action == "restore":
        st.session_state.pending_saved_backtest_restore = None
    else:
        _finish_natural_language_request()


def _attach_restored_backtest(original_run_id: str, backtest_state: dict) -> None:
    """Replace one compact cloud summary with its reconstructed full result."""

    chat = _active_nl_chat()
    for message in reversed(chat.get("messages", [])):
        summary = message.get("backtest_summary")
        if not isinstance(summary, dict):
            continue
        if str(summary.get("run_id", "")) != str(original_run_id):
            continue
        message["backtest_state"] = copy.deepcopy(backtest_state)
        message.pop("backtest_summary", None)
        break
    chat["last_backtest_state"] = copy.deepcopy(backtest_state)


def _scroll_to_chat_result(run_id: str) -> None:
    """Move to the beginning of a new result once, never to the page bottom."""

    safe_id = re.sub(r"[^A-Za-z0-9_-]", "", str(run_id))
    if not safe_id:
        return
    components.html(
        f"""
        <script>
        (() => {{
          const id = "pq-chat-result-{safe_id}";
          let attempts = 0;
          const focusResult = () => {{
            const target = window.parent.document.getElementById(id);
            if (target) {{
              target.scrollIntoView({{behavior: "smooth", block: "start"}});
              return;
            }}
            if (attempts++ < 24) window.setTimeout(focusResult, 50);
          }};
          window.requestAnimationFrame(focusResult);
        }})();
        </script>
        """,
        height=0,
        scrolling=False,
    )


FREE_PREVIEW_ASSETS = {
    "BTC-USD": "Bitcoin",
    "ETH-USD": "Ethereum",
}
FREE_PREVIEW_STRATEGIES = {
    "momentum": "Momentum",
    "rsi": "RSI recovery",
}
FREE_PREVIEW_PROMPTS = {
    ("BTC-USD", "momentum"): (
        "Historically simulate a BTC-USD momentum strategy on 1-hour candles. "
        "Enter long when the 9-period EMA crosses above the 21-period EMA while "
        "price is above its 100-period SMA. Exit when the 9-period EMA crosses "
        "back below the 21-period EMA. Use a 4% simulated stop loss and halt the "
        "historical test at a 15% maximum strategy drawdown. Do not add take-profit "
        "or daily loss rules yet."
    ),
    ("BTC-USD", "rsi"): (
        "Historically simulate a BTC-USD RSI recovery strategy on 1-hour candles. "
        "Enter long when RSI 14 crosses back above 35 after being below 30. Exit "
        "when RSI 14 crosses above 60 or falls back below 40. Use a 4% simulated "
        "stop loss and halt the historical test at a 15% maximum strategy drawdown. "
        "Do not add take-profit or daily loss rules yet."
    ),
    ("ETH-USD", "momentum"): (
        "Historically simulate an ETH-USD momentum strategy on 1-hour candles. "
        "Enter long when the 9-period EMA crosses above the 21-period EMA while "
        "price is above its 100-period SMA. Exit when the 9-period EMA crosses "
        "back below the 21-period EMA. Use a 4% simulated stop loss and halt the "
        "historical test at a 15% maximum strategy drawdown. Do not add take-profit "
        "or daily loss rules yet."
    ),
    ("ETH-USD", "rsi"): (
        "Historically simulate an ETH-USD RSI recovery strategy on 1-hour candles. "
        "Enter long when RSI 14 crosses back above 35 after being below 30. Exit "
        "when RSI 14 crosses above 60 or falls back below 40. Use a 4% simulated "
        "stop loss and halt the historical test at a 15% maximum strategy drawdown. "
        "Do not add take-profit or daily loss rules yet."
    ),
}
FREE_PREVIEW_TUTORIAL_STAGES = {
    "choose_asset",
    "choose_strategy",
    "ready",
    "first_running",
    "first_complete",
    "merge_running",
    "merge_complete",
    "risk_running",
    "risk_complete",
    "custom",
}


def _free_preview_tutorial_state(chat: dict) -> dict:
    state = chat.get("preview_tutorial")
    if not isinstance(state, dict):
        state = {
            "asset": "",
            "strategy": "",
            "stage": "custom" if chat.get("messages") else "choose_asset",
        }
        chat["preview_tutorial"] = state
    stage = str(state.get("stage", "")).strip()
    if stage not in FREE_PREVIEW_TUTORIAL_STAGES:
        state["stage"] = "custom" if chat.get("messages") else "choose_asset"
    if state.get("asset") not in FREE_PREVIEW_ASSETS:
        state["asset"] = ""
    if state.get("strategy") not in FREE_PREVIEW_STRATEGIES:
        state["strategy"] = ""
    return state


def _free_preview_merge_prompt(asset: str) -> str:
    return (
        f"Combine the two ideas for {asset} on 1-hour candles into one historical "
        "simulation. Enter long when the 9-period EMA crosses above the 21-period "
        "EMA while price is above its 100-period SMA and RSI 14 is between 45 and "
        "70. Exit when the 9-period EMA crosses below the 21-period EMA or RSI 14 "
        "crosses below 40. Keep the 4% simulated stop loss and 15% maximum strategy "
        "drawdown. Do not add take-profit or daily loss rules yet."
    )


def _free_preview_risk_prompt(asset: str) -> str:
    return (
        f"Keep the latest combined {asset} strategy and its entry and exit rules "
        "unchanged. Keep the 4% stop loss and 15% maximum strategy drawdown, then "
        "add an 8% take profit and a 3% maximum daily loss. Run the historical "
        "backtest again."
    )


def _queue_free_preview_tutorial_prompt(
    chat: dict,
    prompt: str,
    *,
    running_stage: str,
) -> None:
    state = _free_preview_tutorial_state(chat)
    state["stage"] = running_stage
    _queue_natural_language_prompt(prompt)


def _complete_free_preview_tutorial_step() -> None:
    state = _free_preview_tutorial_state(_active_nl_chat())
    state["stage"] = {
        "first_running": "first_complete",
        "merge_running": "merge_complete",
        "risk_running": "risk_complete",
    }.get(str(state.get("stage")), str(state.get("stage")))


def _restore_free_preview_tutorial_step() -> None:
    state = _free_preview_tutorial_state(_active_nl_chat())
    state["stage"] = {
        "first_running": "ready",
        "merge_running": "first_complete",
        "risk_running": "merge_complete",
    }.get(str(state.get("stage")), str(state.get("stage")))


def _render_beta_access_code(*, key_prefix: str) -> None:
    expected_code = str(os.getenv("POCKETQUANT_ACCESS_CODE", "")).strip()
    if not expected_code:
        return
    with st.expander("I have an access code", expanded=False):
        submitted_code = st.text_input(
            "Access code",
            type="password",
            key=f"{key_prefix}_access_code_input",
        )
        if st.button(
            "Use access code",
            key=f"{key_prefix}_access_code_submit",
            use_container_width=True,
        ):
            if submitted_code.strip() != expected_code:
                st.error("That access code is not valid.")
            else:
                st.session_state.beta_access_granted = True
                st.session_state._access_tier = billing_service.ACCESS_BETA
                st.rerun()


def _render_upgrade_offer(*, key_prefix: str, exhausted: bool) -> None:
    notice = str(st.session_state.pop("_billing_return_notice", "")).strip()
    if notice == "success":
        st.info(
            "Payment received. PocketQuant is confirming your access; refresh below "
            "if the full workspace does not open within a few seconds."
        )
    elif notice == "cancelled":
        st.info("Checkout was closed. Nothing was charged.")

    headline = "Keep testing every idea" if exhausted else "Join the paid beta"
    introduction = (
        "Your five free prompts are complete. Your chats and results stay saved."
        if exhausted
        else "Continue whenever you are ready—your free prompts do not expire."
    )
    st.markdown(
        f"""
        <div class="pq-upgrade-card">
          <div class="pq-upgrade-kicker">PAID BETA · EUR 6.99 / MONTH</div>
          <div class="pq-upgrade-title">{headline}</div>
          <div class="pq-upgrade-copy">{introduction}</div>
          <div class="pq-upgrade-benefits">
            <span>Unlimited idea tests</span><span>LiteScript</span>
            <span>Research</span><span>Learn LiteScript</span><span>Cloud save</span>
          </div>
          <div class="pq-upgrade-note">Founding price for your uninterrupted subscription. Cancel monthly. Live trading is not included.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "Describe it. Wait about 20 seconds. See what it would have done, every "
        "simulated trade, and where the strategy failed."
    )

    billing_state = _current_billing_state()
    subscription_status = str(billing_state.get("status", "")).strip().lower()
    legal_profile = legal_terms.load_legal_profile()
    legal_ready = legal_terms.legal_profile_is_complete(legal_profile)
    accepted_terms = False
    requested_early_access = False
    if legal_ready:
        st.markdown("#### Before continuing to Stripe")
        st.caption(
            "€6.99 per month. Cancel monthly. Your subscription unlocks the full "
            "research workspace; live trading is not included."
        )
        accepted_terms = st.checkbox(
            "Ich habe die Nutzungsbedingungen und die Widerrufsbelehrung "
            "gelesen und akzeptiere sie.",
            key=f"{key_prefix}_terms_accepted",
        )
        requested_early_access = st.checkbox(
            "Ich verlange ausdrücklich, dass PocketQuant mir den digitalen "
            "Zugang bereits vor Ablauf der 14-tägigen Widerrufsfrist bereitstellt. "
            "Mir ist bekannt, dass bei einem Widerruf ein anteiliger Betrag für "
            "bereits erbrachte Leistungen anfallen kann.",
            key=f"{key_prefix}_early_access_requested",
        )
        with st.expander("Read price details, terms and cancellation", expanded=False):
            st.markdown(legal_terms.precontract_markdown(legal_profile))
    else:
        st.error("Checkout is temporarily unavailable.")

    checkout_url = str(st.session_state.get("_billing_checkout_url", "")).strip()
    checkout_authorized = legal_ready and accepted_terms and requested_early_access
    if not checkout_authorized:
        checkout_url = ""
        st.session_state.pop("_billing_checkout_url", None)

    if billing_service.checkout_available() and legal_ready:
        if subscription_status in {"past_due", "unpaid", "paused", "trialing"}:
            st.warning("Your subscription needs attention before access can continue.")
            _render_subscription_management()
        elif st.button(
            (
                "Start test subscription · €6.99/month"
                if billing_service.stripe_test_mode_required()
                else "Join the paid beta · EUR 6.99/month"
            ),
            type="primary",
            key=f"{key_prefix}_create_checkout",
            use_container_width=True,
            disabled=not checkout_authorized,
        ):
            try:
                checkout_url = billing_service.create_checkout_session(
                    str(st.session_state.auth_uid),
                    str(st.session_state.get("auth_email", "")),
                    billing_state,
                )
            except billing_service.BillingConfigurationError as exc:
                st.error(str(exc))
            except Exception:
                st.error("Secure checkout is temporarily unavailable.")
            else:
                st.session_state._billing_checkout_url = checkout_url
        if checkout_url:
            st.success("Your secure Stripe checkout is ready.")
            st.link_button(
                "Open Stripe Checkout",
                checkout_url,
                use_container_width=True,
                type="primary",
            )

    if st.button(
        "Refresh access",
        key=f"{key_prefix}_refresh_subscription",
        use_container_width=True,
    ):
        st.session_state.pop("_billing_checkout_url", None)
        _current_billing_state(force=True)
        _current_access_tier(force_billing_refresh=True)
        st.rerun()
    _render_beta_access_code(key_prefix=key_prefix)


@st.dialog("Unlock PocketQuant", width="large")
def _free_upgrade_dialog() -> None:
    _render_upgrade_offer(key_prefix="free_upgrade_dialog", exhausted=False)


def _open_free_preview_custom_input(chat: dict) -> None:
    _free_preview_tutorial_state(chat)["stage"] = "custom"
    st.rerun()


def _render_free_start_guide(chat: dict, usage: dict) -> str:
    remaining = int(usage.get("remaining", 0) or 0)
    used = int(usage.get("used", 0) or 0)
    has_messages = bool(chat.get("messages"))
    state = _free_preview_tutorial_state(chat)
    stage = str(state.get("stage"))
    chat_key = str(chat.get("id", "preview"))

    if not has_messages and stage != "custom":
        st.markdown(
            """
            <div class="pq-free-start">
              <div class="pq-free-kicker">YOUR FIRST BACKTEST · ABOUT 60 SECONDS</div>
              <div class="pq-free-title">Choose. Click. See the result.</div>
              <div class="pq-free-copy">No setup and no tutorial reading. Pick a market and an idea; PocketQuant prepares the request and runs the historical test for you.</div>
              <div class="pq-free-steps">
                <div><b>1</b><span>Choose Bitcoin or Ethereum.</span></div>
                <div><b>2</b><span>Choose Momentum or RSI.</span></div>
                <div><b>3</b><span>Run it and inspect every simulated trade.</span></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not has_messages and stage == "choose_asset":
        st.markdown("### 1. What would you like to test?")
        bitcoin_col, ethereum_col = st.columns(2)
        for column, asset in zip((bitcoin_col, ethereum_col), FREE_PREVIEW_ASSETS):
            with column:
                if st.button(
                    f"{FREE_PREVIEW_ASSETS[asset]} · {asset}",
                    key=f"free_preview_asset_{chat_key}_{asset}",
                    use_container_width=True,
                    type="primary" if asset == "BTC-USD" else "secondary",
                ):
                    state["asset"] = asset
                    state["stage"] = "choose_strategy"
                    st.rerun()

    elif not has_messages and stage == "choose_strategy":
        asset = str(state.get("asset"))
        st.caption(f"Selected market · {FREE_PREVIEW_ASSETS.get(asset, asset)}")
        st.markdown("### 2. Which idea should go first?")
        momentum_col, rsi_col = st.columns(2)
        for column, strategy in zip(
            (momentum_col, rsi_col), FREE_PREVIEW_STRATEGIES
        ):
            with column:
                if st.button(
                    FREE_PREVIEW_STRATEGIES[strategy],
                    key=f"free_preview_strategy_{chat_key}_{strategy}",
                    use_container_width=True,
                    type="primary" if strategy == "momentum" else "secondary",
                ):
                    state["strategy"] = strategy
                    state["stage"] = "ready"
                    st.rerun()
        if st.button(
            "← Choose another market",
            key=f"free_preview_back_asset_{chat_key}",
        ):
            state.update({"asset": "", "strategy": "", "stage": "choose_asset"})
            st.rerun()

    elif not has_messages and stage == "ready":
        asset = str(state.get("asset"))
        strategy = str(state.get("strategy"))
        prompt = FREE_PREVIEW_PROMPTS.get((asset, strategy), "")
        st.caption(
            f"{FREE_PREVIEW_ASSETS.get(asset, asset)} · "
            f"{FREE_PREVIEW_STRATEGIES.get(strategy, strategy)}"
        )
        st.markdown("### 3. Your first request is ready")
        st.text_area(
            "PocketQuant will test this",
            value=prompt,
            height=150,
            disabled=True,
            key=f"free_preview_ready_prompt_{chat_key}_{asset}_{strategy}",
        )
        if st.button(
            "Run my first backtest",
            key=f"free_preview_run_first_{chat_key}",
            type="primary",
            use_container_width=True,
            disabled=remaining <= 0,
        ):
            _queue_free_preview_tutorial_prompt(
                chat,
                prompt,
                running_stage="first_running",
            )
        if st.button(
            "← Change my choices",
            key=f"free_preview_change_choices_{chat_key}",
        ):
            state.update({"strategy": "", "stage": "choose_strategy"})
            st.rerun()

    if not has_messages and stage in {"choose_asset", "choose_strategy", "ready"}:
        st.divider()
        if st.button(
            "Test your own strategy now — simply describe it",
            key=f"free_preview_skip_{chat_key}_{stage}",
            use_container_width=True,
        ):
            _open_free_preview_custom_input(chat)

    progress_value = min(1.0, max(0.0, used / billing_service.FREE_NL_PROMPT_LIMIT))
    st.progress(
        progress_value,
        text=f"{remaining} of 5 free prompts remaining",
    )
    if has_messages and remaining > 0:
        st.caption(
            "Each message that starts a historical test uses one free prompt."
        )
    return str(_free_preview_tutorial_state(chat).get("stage"))


def _render_free_tutorial_next_step(chat: dict, usage: dict) -> str:
    remaining = int(usage.get("remaining", 0) or 0)
    state = _free_preview_tutorial_state(chat)
    stage = str(state.get("stage"))
    asset = str(state.get("asset"))
    chat_key = str(chat.get("id", "preview"))
    if remaining <= 0:
        return stage

    if stage == "ready" and chat.get("messages"):
        prompt = FREE_PREVIEW_PROMPTS.get(
            (asset, str(state.get("strategy"))),
            "",
        )
        with st.chat_message("assistant", avatar=ai_chat_avatar()):
            st.markdown(
                "### Let's try that once more\n"
                "The first test did not finish. Your choices are still saved, so "
                "you can retry without starting over."
            )
            if st.button(
                "Retry my first backtest",
                key=f"free_preview_retry_first_{chat_key}",
                type="primary",
                use_container_width=True,
                disabled=not bool(prompt),
            ):
                _queue_free_preview_tutorial_prompt(
                    chat,
                    prompt,
                    running_stage="first_running",
                )
            if st.button(
                "Test my own strategy instead",
                key=f"free_preview_own_after_failure_{chat_key}",
                use_container_width=True,
            ):
                _open_free_preview_custom_input(chat)

    elif stage == "first_complete":
        with st.chat_message("assistant", avatar=ai_chat_avatar()):
            st.markdown(
                "### Now let's merge the two ideas\n"
                "You started with one. Next, combine **Momentum + RSI** and see "
                "how the historical result changes."
            )
            merge_prompt = _free_preview_merge_prompt(asset)
            with st.expander("See the next ready-made request", expanded=False):
                st.write(merge_prompt)
            if st.button(
                "Merge Momentum + RSI",
                key=f"free_preview_merge_{chat_key}",
                type="primary",
                use_container_width=True,
            ):
                _queue_free_preview_tutorial_prompt(
                    chat,
                    merge_prompt,
                    running_stage="merge_running",
                )
            if st.button(
                "Test my own strategy instead",
                key=f"free_preview_own_after_first_{chat_key}",
                use_container_width=True,
            ):
                _open_free_preview_custom_input(chat)

    elif stage == "merge_complete":
        with st.chat_message("assistant", avatar=ai_chat_avatar()):
            st.markdown(
                "### How do you want to continue?\n"
                "The combined idea is now tested. Continue with your own idea, "
                "or add a simple risk-management layer and compare the result."
            )
            own_col, risk_col = st.columns(2)
            with own_col:
                if st.button(
                    "Test my own strategy",
                    key=f"free_preview_own_after_merge_{chat_key}",
                    use_container_width=True,
                ):
                    _open_free_preview_custom_input(chat)
            with risk_col:
                if st.button(
                    "Add risk management",
                    key=f"free_preview_risk_{chat_key}",
                    type="primary",
                    use_container_width=True,
                ):
                    _queue_free_preview_tutorial_prompt(
                        chat,
                        _free_preview_risk_prompt(asset),
                        running_stage="risk_running",
                    )

    elif stage == "risk_complete":
        with st.chat_message("assistant", avatar=ai_chat_avatar()):
            st.markdown(
                "### Your turn\n"
                "You have tested one idea, combined two signals, and added risk "
                "rules. Now describe any strategy you want to test."
            )
    return str(_free_preview_tutorial_state(chat).get("stage"))


def render_natural_language_chat_workspace():
    chat = _active_nl_chat()
    messages = chat.get("messages", [])
    inline_status = None
    requested_scroll_id = str(
        st.session_state.get("_nl_scroll_to_result_run_id", "") or ""
    )
    rendered_scroll_target = ""

    access_tier = _current_access_tier()
    free_preview = access_tier == billing_service.ACCESS_FREE
    usage = _current_free_prompt_usage() if free_preview else {}
    tutorial_stage = "custom"
    if free_preview:
        tutorial_stage = _render_free_start_guide(chat, usage)

    chat_id = str(chat.get("id", ""))

    if not free_preview:
        with st.container(key="nl_chat_model_bar"):
            model_col, evaluation_col = st.columns(2, gap="small")
            with model_col:
                with st.popover("Model settings", use_container_width=True):
                    selected_model = st.selectbox(
                        "Model",
                        options=list(LLM_MODEL_OPTIONS.keys()),
                        key="selected_llm_model",
                    )
                    st.caption(LLM_MODEL_OPTIONS[selected_model])
                    selected_reasoning_effort = st.selectbox(
                        "Reasoning",
                        options=list(REASONING_EFFORT_OPTIONS.keys()),
                        key="selected_reasoning_effort",
                    )
                    st.caption(REASONING_EFFORT_OPTIONS[selected_reasoning_effort])
                    st.selectbox(
                        "Capabilities",
                        options=list(CAPABILITY_MODE_LABELS),
                        format_func=lambda value: CAPABILITY_MODE_LABELS[value],
                        key="strategy_capability_mode",
                        help=(
                            "Normal keeps the current compact prompt. Advanced functions adds "
                            "causal price-action features. Portfolio mode also enables books, "
                            "order ladders, runtime exposure measurements, and coordinated "
                            "multi-asset execution."
                        ),
                    )
                    memory_count = len(_strategy_memory_items())
                    st.caption(f"Memory: {memory_count}/{MAX_STRATEGY_ITERATION_MEMORY}")
                    if st.button("Clear Memory", use_container_width=True, key="clear_nl_chat_memory"):
                        clear_strategy_iteration_memory()
                        st.rerun()
            with evaluation_col:
                with st.popover("Data & calibration", use_container_width=True):
                    render_evaluation_controls("nl")

    with st.container(
        key=f"nl_chat_history_{chat['id']}",
        border=False,
    ):
        if not messages and (not free_preview or tutorial_stage == "custom"):
            with st.chat_message("assistant", avatar=ai_chat_avatar()):
                st.markdown(
                    "Tell me a rule you could recognize on a chart. I will turn it "
                    "into fixed instructions, test it on historical prices and show "
                    "you what happened."
                )

        has_message_backtests = False
        for message_index, message in enumerate(messages):
            if not isinstance(message, dict):
                continue
            role = "assistant" if message.get("role") == "assistant" else "user"
            avatar = ai_chat_avatar() if role == "assistant" else user_chat_avatar()
            message_backtest_state = message.get("backtest_state")
            message_run_id = (
                str(message_backtest_state.get("run_id", ""))
                if isinstance(message_backtest_state, dict)
                else ""
            )
            if requested_scroll_id and message_run_id == requested_scroll_id:
                safe_run_id = re.sub(r"[^A-Za-z0-9_-]", "", message_run_id)
                st.markdown(
                    f'<div id="pq-chat-result-{safe_run_id}" style="scroll-margin-top:5.4rem"></div>',
                    unsafe_allow_html=True,
                )
                rendered_scroll_target = message_run_id
            with st.chat_message(role, avatar=avatar):
                content = str(message.get("content", "")).strip()
                if content:
                    st.markdown(content)
                strategy_json = message.get("strategy_json")
                saved_backtest_summary = message.get("backtest_summary")
                if (
                    not free_preview
                    and isinstance(strategy_json, dict)
                    and not isinstance(message_backtest_state, dict)
                ):
                    st.caption("The saved strategy definition is ready to restore.")
                if isinstance(message_backtest_state, dict):
                    has_message_backtests = True
                    render_backtest_results(message_backtest_state, chat_mode=True)
                # Cloud history already keeps the assistant's result sentence and
                # exact strategy. Re-running a saved backtest automatically makes
                # an ordinary reconnect feel like navigation away from the chat.
                # Full in-memory results stay attached for the active session.

        restoring_saved_result = bool(
            st.session_state.get("pending_saved_backtest_restore")
        )
        if st.session_state.get("pending_nl_chat_message") or restoring_saved_result:
            with st.chat_message("assistant", avatar=ai_chat_avatar()):
                st.markdown(
                    f"""
                    <div class="pq-chat-working">
                      <span class="pq-chat-working-pulse"></span>
                      <div><strong>{'PocketQuant is restoring the full result' if restoring_saved_result else 'PocketQuant is building your backtest'}</strong><span>{'Loading the saved rules, rebuilding historical candles and restoring the Chart Suite.' if restoring_saved_result else 'Reading the idea, preparing historical prices and running the fixed rules.'}</span></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                inline_status = st.status(
                    "Restoring charts…" if restoring_saved_result else "Reading your idea…",
                    expanded=True,
                )

        chat_backtest_state = chat.get("last_backtest_state")
        if chat_backtest_state is not None and not has_message_backtests:
            render_backtest_results(chat_backtest_state, chat_mode=True)

        if free_preview and messages:
            tutorial_stage = _render_free_tutorial_next_step(chat, usage)

    remaining = int(usage.get("remaining", 0) or 0) if free_preview else 1
    temporarily_unavailable = bool(usage.get("temporarily_unavailable"))
    if free_preview and remaining > 0:
        if st.button(
            "Unlock the full workspace · €6.99/month",
            key=f"open_free_upgrade_{chat['id']}",
            use_container_width=True,
        ):
            _free_upgrade_dialog()
    free_input_available = tutorial_stage in {"custom", "risk_complete"}
    if not free_preview or (remaining > 0 and free_input_available):
        prompt = st.chat_input(
            (
                "Describe your own strategy in one or two sentences"
                if free_preview
                else "Describe your idea in one or two sentences"
            ),
            key=f"nl_chat_input_{chat['id']}",
        )
        if prompt:
            _queue_natural_language_prompt(prompt)
    elif temporarily_unavailable:
        st.warning("Free prompts are temporarily unavailable. Please try again shortly.")

    if free_preview and remaining <= 0 and not temporarily_unavailable:
        _render_upgrade_offer(key_prefix="free_nl", exhausted=True)

    # This must be the final UI delta in the workspace. Streamlit mounts the
    # chat input late, and scrolling earlier lets that input steal focus again.
    if rendered_scroll_target:
        st.session_state.pop("_nl_scroll_to_result_run_id", None)
        _scroll_to_chat_result(rendered_scroll_target)

    return inline_status


def _attach_lite_nl_restored_backtest(original_run_id: str, state: dict) -> None:
    chat = _active_lite_nl_chat()
    for message in reversed(chat.get("messages", [])):
        summary = message.get("backtest_summary")
        if not isinstance(summary, dict):
            continue
        if str(summary.get("run_id", "")) != str(original_run_id):
            continue
        message["backtest_state"] = copy.deepcopy(state)
        message.pop("backtest_summary", None)
        break
    chat["last_backtest_state"] = copy.deepcopy(state)


def _render_lite_nl_saved_summary(summary: dict, *, key: str) -> None:
    metrics = summary.get("metrics", {}) if isinstance(summary, dict) else {}
    if not isinstance(metrics, dict):
        return
    st.caption("Saved Lite NL backtest")
    columns = st.columns(3)
    columns[0].metric(
        "Return",
        f"{float(metrics.get('total_return_pct', 0.0)):.2f}%",
    )
    columns[1].metric(
        "Drawdown",
        f"{float(metrics.get('max_drawdown_pct', 0.0)):.2f}%",
    )
    columns[2].metric("Trades", str(int(metrics.get("total_trades", 0))))
    if st.button(
        "Restore full result and Chart Suite",
        key=f"restore_lite_nl_{key}",
        type="primary",
        use_container_width=True,
    ):
        st.session_state.pending_lite_nl_restore = {
            "run_id": str(summary.get("run_id", "saved")),
            "summary": copy.deepcopy(summary),
        }
        st.rerun()


def render_lite_nl_workspace() -> None:
    """Generate LiteScript in chat, then use the unchanged deterministic engine."""

    chat = _active_lite_nl_chat()
    pending_message = str(st.session_state.get("pending_lite_nl_message", "")).strip()
    restore_request = st.session_state.get("pending_lite_nl_restore")
    request_running = bool(pending_message or restore_request)

    st.markdown("<div class='pq-section-title'>Lite NL</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='pq-section-subtitle'>Describe a strategy, receive readable LiteScript, and run it through the same deterministic backtester.</div>",
        unsafe_allow_html=True,
    )
    with st.container(key="lite_nl_model_bar"):
        model_col, data_col = st.columns(2, gap="small")
        with model_col:
            with st.popover("Model settings", use_container_width=True):
                selected_model = st.selectbox(
                    "Model",
                    options=list(LLM_MODEL_OPTIONS.keys()),
                    key="selected_llm_model",
                )
                st.caption(LLM_MODEL_OPTIONS[selected_model])
                selected_effort = st.selectbox(
                    "Reasoning",
                    options=list(REASONING_EFFORT_OPTIONS.keys()),
                    key="selected_reasoning_effort",
                )
                st.caption(REASONING_EFFORT_OPTIONS[selected_effort])
        with data_col:
            with st.popover("Data & calibration", use_container_width=True):
                render_evaluation_controls("lite_nl")

    with st.container(key=f"lite_nl_history_{chat['id']}", border=False):
        messages = chat.get("messages", [])
        if not messages:
            with st.chat_message("assistant", avatar=ai_chat_avatar()):
                st.markdown(
                    "Describe any neutral historical strategy rule. I will write the "
                    "complete LiteScript first; PocketQuant then compiles and tests that "
                    "exact source without asking the model to simulate anything."
                )
        for index, message in enumerate(messages):
            role = "assistant" if message.get("role") == "assistant" else "user"
            avatar = ai_chat_avatar() if role == "assistant" else user_chat_avatar()
            with st.chat_message(role, avatar=avatar):
                content = str(message.get("content", "")).strip()
                if content:
                    st.markdown(content)
                source = str(message.get("litescript", "")).strip()
                if source:
                    with st.expander("View LiteScript", expanded=False):
                        st.code(source, language="python")
                        if st.button(
                            "Open in LiteScript editor",
                            key=f"lite_nl_open_source_{chat['id']}_{index}",
                            use_container_width=True,
                        ):
                            replace_litescript_editor_text(source)
                            st.session_state.pending_workspace_mode = "LiteScript"
                            st.rerun()
                backtest_state = message.get("backtest_state")
                if isinstance(backtest_state, dict):
                    render_backtest_results(backtest_state, chat_mode=True)
                # Compact cloud summaries are intentionally silent here. The
                # conversation remains readable without inserting restore cards
                # or triggering a second backtest after a reconnect.

        if request_running:
            with st.chat_message("assistant", avatar=ai_chat_avatar()):
                st.markdown(
                    "<div class='pq-chat-working'><span class='pq-chat-working-pulse'></span>"
                    "<div><strong>PocketQuant is preparing LiteScript</strong>"
                    "<span>The source is compiler-checked before historical data is simulated.</span>"
                    "</div></div>",
                    unsafe_allow_html=True,
                )

    if not request_running:
        prompt = st.chat_input(
            "Describe a strategy or ask for a change",
            key=f"lite_nl_input_{chat['id']}",
        )
        if prompt:
            _queue_lite_nl_prompt(prompt)
            st.rerun()
        return

    status = st.status(
        "Restoring deterministic result…" if restore_request else "Writing LiteScript…",
        expanded=True,
    )
    generated: dict | None = None
    try:
        backtester = load_backtester_module()
        if isinstance(restore_request, dict):
            summary = restore_request.get("summary", {})
            strategy = summary.get("strategy") if isinstance(summary, dict) else None
            if not isinstance(strategy, dict):
                raise ValueError("The saved Lite NL result has no restorable strategy.")
            source = ""
            generated = {
                "litescript": source,
                "generated_strategy_json": copy.deepcopy(strategy),
            }
            saved_evaluation = summary.get("evaluation", {})
            evaluation_config = normalize_evaluation_config(
                calibration_enabled=bool(saved_evaluation.get("calibration_enabled", True)),
                calibration_percent=int(saved_evaluation.get("calibration_percent", DEFAULT_CALIBRATION_PERCENT)),
                test_window=(
                    int(saved_evaluation.get("test_start_percent", 1)),
                    int(saved_evaluation.get("test_end_percent", 100)),
                ),
            )
        else:
            status.write("Translating the conversation into complete LiteScript.")
            generated = request_litescript(
                backtester,
                build_lite_nl_chat_prompt(pending_message),
                st.session_state.selected_llm_model,
                st.session_state.selected_reasoning_effort,
            )
            source = generated["litescript"]
            strategy = generated["generated_strategy_json"]
            evaluation_config = current_evaluation_config()

        status.write("Running the compiler output through the existing backtester.")
        result = run_strategy_backtest(
            backtester,
            strategy,
            evaluation_config=evaluation_config,
            market_data_fetcher=market_data_router.market_data_fetcher_for_access_tier(
                backtester,
                _current_access_tier(),
            ),
        )
        run_id = (
            str(restore_request.get("run_id", "saved"))
            if isinstance(restore_request, dict)
            else str(int(time.time() * 1000))
        )
        persist_backtest_state(run_id=run_id, input_mode="Lite NL", **result)
        full_state = copy.deepcopy(st.session_state.last_backtest_state)
        metrics = result["metrics"]
        assistant_text = (
            "LiteScript compiled and the historical simulation completed: "
            f"return {float(metrics['total_return_pct']):.2f}%, drawdown "
            f"{float(metrics['max_drawdown_pct']):.2f}%, trades "
            f"{int(metrics['total_trades'])}."
        )
        if isinstance(restore_request, dict):
            _attach_lite_nl_restored_backtest(run_id, full_state)
        else:
            append_lite_nl_message(
                "assistant",
                assistant_text,
                litescript=source,
                strategy_payload=result["strategy"],
                backtest_state=full_state,
            )
            chat["last_backtest_state"] = full_state
        st.session_state.pending_lite_nl_message = ""
        st.session_state.pending_lite_nl_restore = None
        status.update(label="LiteScript backtest completed.", state="complete")
        _autosave_cloud_workspace()
        st.rerun()
    except InvestmentAdviceSafetyError as exc:
        append_lite_nl_message("assistant", str(exc))
        st.session_state.pending_lite_nl_message = ""
        st.session_state.pending_lite_nl_restore = None
        status.update(label="Request blocked.", state="error")
        _autosave_cloud_workspace()
        st.rerun()
    except Exception as exc:
        source = (
            str(generated.get("litescript", ""))
            if isinstance(generated, dict)
            else str(getattr(exc, "litescript", ""))
        )
        append_lite_nl_message(
            "assistant",
            build_strategy_failure_message([str(exc)]),
            litescript=source or None,
            strategy_payload=(
                generated.get("generated_strategy_json")
                if isinstance(generated, dict)
                else None
            ),
        )
        st.session_state.pending_lite_nl_message = ""
        st.session_state.pending_lite_nl_restore = None
        status.update(label="Lite NL backtest failed.", state="error")
        _autosave_cloud_workspace()
        st.rerun()


def render_result_review_panel(run_id: str) -> bool:
    with st.container(border=True):
        st.subheader("Review And Rerun")
        st.caption(
            "Write what should change. The next generation receives this message plus the saved strategy iteration memory."
        )
        review_text = st.text_area(
            "Review Message",
            value=st.session_state.get("result_review_text", ""),
            placeholder="Example: preserve the higher-low setup, but make the RSI 55 cancel window shorter",
            height=120,
            key=f"result_review_text_{run_id}",
        )
        memory_count = len(_strategy_memory_items())
        c1, c2 = st.columns([0.7, 0.3])
        with c1:
            st.caption(f"Memory used on rerun: `{memory_count}/{MAX_STRATEGY_ITERATION_MEMORY}` iterations")
        with c2:
            submitted = st.button(
                "Review Strategy",
                type="primary",
                use_container_width=True,
                key=f"result_review_submit_{run_id}",
            )
        if submitted:
            cleaned = str(review_text).strip()
            if not cleaned:
                st.warning("Add a review message before rerunning.")
                return False
            st.session_state.retry_feedback_text = cleaned
            st.session_state.result_review_text = cleaned
            st.session_state.pending_result_review_retry = True
            st.rerun()
    return False


def _download_dataframe_button(df: pd.DataFrame, label: str, filename: str, key: str):
    if not isinstance(df, pd.DataFrame) or df.empty:
        st.caption(f"{label}: no rows available.")
        return
    st.download_button(
        label,
        data=df.to_csv(index=True).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        use_container_width=True,
        key=key,
    )


def _render_safe_dataframe(
    df: pd.DataFrame,
    *,
    max_rows: int = 250,
    tail: bool = False,
    show_index: bool = False,
) -> None:
    """Render a bounded HTML table without Streamlit's PyArrow conversion.

    Backtest results can contain mixed pandas/numpy values.  In production the
    native Arrow conversion used by ``st.dataframe`` has repeatedly segfaulted,
    terminating the whole Streamlit process and therefore its authenticated
    browser sessions.  HTML serialization is slower for huge tables, so the UI
    deliberately shows a bounded preview while CSV export retains every row.
    """

    if not isinstance(df, pd.DataFrame) or df.empty:
        st.caption("No rows available.")
        return

    row_limit = max(1, int(max_rows))
    original_rows = len(df)
    preview = df.tail(row_limit) if tail else df.head(row_limit)
    html_table = preview.to_html(
        index=show_index,
        escape=True,
        border=0,
        classes=["pq-safe-dataframe"],
        na_rep="—",
    )
    st.markdown(
        """
        <style>
        .pq-safe-dataframe-shell {
            width: 100%; overflow: auto; border: 1px solid #e4e5e8;
            border-radius: 10px; background: #fff;
        }
        table.pq-safe-dataframe {
            width: 100%; border-collapse: collapse; font-size: .78rem;
            white-space: nowrap; color: #202228;
        }
        table.pq-safe-dataframe th {
            position: sticky; top: 0; z-index: 1; background: #f7f7f8;
            color: #656870; font-weight: 650; text-align: left;
        }
        table.pq-safe-dataframe th, table.pq-safe-dataframe td {
            padding: .48rem .62rem; border-bottom: 1px solid #ececef;
            vertical-align: top;
        }
        table.pq-safe-dataframe tbody tr:last-child td { border-bottom: 0; }
        table.pq-safe-dataframe tbody tr:hover { background: #fafafe; }
        </style>
        <div class="pq-safe-dataframe-shell">
        """
        + html_table
        + "</div>",
        unsafe_allow_html=True,
    )
    if original_rows > len(preview):
        position = "latest" if tail else "first"
        st.caption(
            f"Showing the {position} {len(preview):,} of {original_rows:,} rows. "
            "CSV export contains the complete table."
        )


def build_signal_diagnostics(all_data_df: pd.DataFrame, trades_df: pd.DataFrame) -> dict:
    if not isinstance(all_data_df, pd.DataFrame) or all_data_df.empty:
        return {
            "rows": 0,
            "entry_signals": 0,
            "pause_signals": 0,
            "strategy_pause_signals": 0,
            "calibration_pause_rows": 0,
            "exit_signals": 0,
            "entries_blocked_by_pause": 0,
            "portfolio_rule_signals": 0,
            "portfolio_group_signals": 0,
            "portfolio_signals_blocked_by_pause": 0,
            "closed_trades": int(len(trades_df)) if isinstance(trades_df, pd.DataFrame) else 0,
        }

    def _count_bool_column(column_name: str) -> int:
        if column_name not in all_data_df.columns:
            return 0
        return int(all_data_df[column_name].fillna(False).astype(bool).sum())

    entry_series = all_data_df.get(
        "entry_allowed",
        pd.Series(False, index=all_data_df.index),
    ).fillna(False).astype(bool)
    pause_series = all_data_df.get(
        "pause_allowed",
        pd.Series(False, index=all_data_df.index),
    ).fillna(False).astype(bool)
    calibration_pause_series = all_data_df.get(
        "__evaluation_pause",
        pd.Series(False, index=all_data_df.index),
    ).fillna(False).astype(bool)
    effective_pause_series = pause_series | calibration_pause_series
    portfolio_rule_columns = [
        column for column in all_data_df.columns
        if str(column).startswith("__portfolio_signal__")
    ]
    portfolio_group_columns = [
        column for column in all_data_df.columns
        if str(column).startswith("__portfolio_group__")
    ]
    portfolio_signal_series = pd.Series(False, index=all_data_df.index)
    for column in portfolio_rule_columns + portfolio_group_columns:
        portfolio_signal_series |= all_data_df[column].fillna(False).astype(bool)

    return {
        "rows": int(len(all_data_df)),
        "entry_signals": _count_bool_column("entry_allowed"),
        "pause_signals": int(effective_pause_series.sum()),
        "strategy_pause_signals": int(pause_series.sum()),
        "calibration_pause_rows": int(calibration_pause_series.sum()),
        "exit_signals": _count_bool_column("exit_allowed"),
        "entries_blocked_by_pause": int((entry_series & effective_pause_series).sum()),
        "portfolio_rule_signals": int(
            sum(_count_bool_column(column) for column in portfolio_rule_columns)
        ),
        "portfolio_group_signals": int(
            sum(_count_bool_column(column) for column in portfolio_group_columns)
        ),
        "portfolio_signals_blocked_by_pause": int(
            (portfolio_signal_series & effective_pause_series).sum()
        ),
        "closed_trades": int(len(trades_df)) if isinstance(trades_df, pd.DataFrame) else 0,
    }


def increment_library_deployment_count(library_id: str):
    if not library_id:
        return
    item = st.session_state.strategy_library.get(str(library_id))
    if item is None:
        return
    item["deployed_count"] = int(item.get("deployed_count", 0)) + 1


def resolve_strategy_item(
    *,
    library_id: str,
    source_label: str,
    strategy_payload: dict,
    metrics: dict,
    curve_df: pd.DataFrame,
    trades_df: pd.DataFrame,
) -> dict:
    existing = st.session_state.strategy_library.get(str(library_id))
    if existing is not None:
        return existing
    return build_strategy_library_item(
        library_id=str(library_id),
        source_label=source_label,
        strategy_payload=strategy_payload,
        metrics=metrics,
        curve_df=curve_df,
        trades_df=trades_df,
    )


def build_evaluation_summary_frame(evaluation: dict) -> pd.DataFrame:
    calibration_enabled = bool(evaluation.get("calibration_enabled", False))
    calibration_percent = int(evaluation.get("calibration_percent", 0))
    test_start = int(evaluation.get("test_start_percent", 1))
    test_end = int(evaluation.get("test_end_percent", 100))
    paused_in_window = int(evaluation.get("paused_rows_in_window", 0))
    portfolio_shadow = bool(evaluation.get("portfolio_shadow_calibration", False))
    return pd.DataFrame(
        [
            {
                "Stage": "Fetched and compiled",
                "Range": "1% → 100%",
                "Rows": int(evaluation.get("full_rows", 0)),
                "Start": evaluation.get("full_start"),
                "End": evaluation.get("full_end"),
                "Execution": "Features only until window selection",
            },
            {
                "Stage": "Adaptive calibration",
                "Range": f"First {calibration_percent}%" if calibration_enabled else "Off",
                "Rows": int(evaluation.get("calibration_rows", 0)),
                "Start": evaluation.get("full_start") if calibration_enabled else None,
                "End": evaluation.get("calibration_end"),
                "Execution": (
                    "Shadow portfolio measured, then reset"
                    if portfolio_shadow
                    else "Entries paused"
                    if calibration_enabled
                    else "No calibration gate"
                ),
            },
            {
                "Stage": "Selected test window",
                "Range": f"{test_start}% → {test_end}%",
                "Rows": int(evaluation.get("selected_rows", 0)),
                "Start": evaluation.get("selected_start"),
                "End": evaluation.get("selected_end"),
                "Execution": (
                    f"{paused_in_window} calibration rows paused"
                    if paused_in_window
                    else "Entries follow strategy and risk rules"
                ),
            },
        ]
    )


def render_evaluation_summary(evaluation: dict) -> None:
    """Render the three evaluation stages without Arrow serialization.

    This summary is always shown after a chat backtest.  Passing its mixed
    timestamp/text dataframe through ``st.dataframe`` invoked PyArrow in the
    Streamlit process and could crash the entire native runtime, destroying the
    authenticated session.  The information is small and reads better as cards.
    """

    summary = build_evaluation_summary_frame(evaluation)
    cards = st.columns(len(summary), gap="small")
    for card, (_, row) in zip(cards, summary.iterrows()):
        with card:
            with st.container(border=True):
                st.caption(str(row["Stage"]).upper())
                st.metric("Rows", f"{int(row['Rows']):,}")
                st.write(str(row["Range"]))
                start = row.get("Start")
                end = row.get("End")
                start_text = "—" if pd.isna(start) else str(start)
                end_text = "—" if pd.isna(end) else str(end)
                st.caption(f"{start_text} → {end_text}")
                st.caption(str(row["Execution"]))


def render_backtest_results(backtest_state: dict, *, chat_mode: bool = False):
    if not backtest_state:
        return

    input_mode = str(backtest_state.get("input_mode", ""))
    strategy = backtest_state["strategy"]
    results_df = backtest_state["results_df"]
    all_data_df = backtest_state["all_data_df"]
    trades_df = backtest_state["trades_df"]
    curve_df = backtest_state["curve_df"]
    metrics = backtest_state["metrics"]
    portfolio_state = backtest_state.get("portfolio_state")
    evaluation = backtest_state.get("evaluation", {})
    window_evaluation = evaluation.get("headline_period") == "selected_test_window"
    headline_label = "Selected test window" if window_evaluation else "Full history"
    run_id = str(backtest_state.get("run_id", "latest"))
    source_mode = (
        "Natural Language"
        if input_mode == "Natural Language"
        else "Lite NL"
        if input_mode == "Lite NL"
        else "LiteScript"
    )
    backtester = load_backtester_module()
    signal_diagnostics = build_signal_diagnostics(all_data_df, trades_df)

    best_library_id = f"{run_id}_strategy"
    best_item = resolve_strategy_item(
        library_id=best_library_id,
        source_label=strategy.get("strategy_id", "Strategy"),
        strategy_payload=strategy,
        metrics=metrics,
        curve_df=curve_df,
        trades_df=trades_df,
    )

    st.markdown("<div class='pq-section-title'>Backtest Result</div>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='pq-section-subtitle'>{headline_label} simulation first, full audit trail below.</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Backtest results can be wrong, may omit real-world costs or market conditions, "
        "and are not investment advice."
    )
    if float(metrics.get("max_drawdown_pct", 0.0) or 0.0) <= -50.0:
        st.warning(
            "This rule set failed the historical stress test and lost most of its "
            "simulated equity. Treat this as a result to reject or revise—not as a "
            "forecast of what the market will do."
        )

    metric_shell = st.container(border=True)
    with metric_shell:
        title_col, source_col, deploy_col = st.columns([0.52, 0.2, 0.28])
        with title_col:
            st.subheader(str(strategy.get("strategy_id", "Strategy")))
            st.caption(build_strategy_brief(strategy))
        with source_col:
            st.metric("Source", source_mode)
            if window_evaluation:
                st.caption(
                    f"Calibration {int(evaluation.get('calibration_percent', 0))}% · "
                    f"Window {int(evaluation.get('test_start_percent', 1))}%–"
                    f"{int(evaluation.get('test_end_percent', 100))}%"
                )
        with deploy_col:
            render_deploy_strategy_button(
                strategy,
                button_key=f"deploy_best_compact_{run_id}",
                source_label=strategy.get("strategy_id", "Strategy"),
                button_label="Deploy",
                library_id=best_library_id,
            )

        sharpe_value = float(metrics.get("sharpe", np.nan))
        sharpe_text = "n/a" if np.isnan(sharpe_value) else f"{sharpe_value:.2f}"
        m1, m2, m3 = st.columns(3)
        m1.metric(f"{headline_label} Return", f"{float(metrics['total_return_pct']):.2f}%")
        m2.metric(f"{headline_label} Sharpe", sharpe_text)
        m3.metric(f"{headline_label} Drawdown", f"{float(metrics['max_drawdown_pct']):.2f}%")

        aux1, aux2, aux3 = st.columns(3)
        aux1.metric("Final Equity", f"{float(metrics['final_equity']):.2f}")
        aux2.metric("Trades", str(int(metrics["total_trades"])))
        aux3.metric("Win Rate", f"{float(metrics['win_rate_pct']):.2f}%")
        if int(metrics["total_trades"]) == 0:
            is_portfolio = isinstance(strategy.get("portfolio"), dict)
            entry_signal_count = (
                int(signal_diagnostics.get("portfolio_rule_signals", 0))
                + int(signal_diagnostics.get("portfolio_group_signals", 0))
                if is_portfolio
                else int(signal_diagnostics.get("entry_signals", 0))
            )
            blocked_entry_count = (
                int(signal_diagnostics.get("portfolio_signals_blocked_by_pause", 0))
                if is_portfolio
                else int(signal_diagnostics.get("entries_blocked_by_pause", 0))
            )
            calibration_pause_count = int(
                signal_diagnostics.get("calibration_pause_rows", 0)
            )
            pause_source = (
                "the adaptive calibration gate or the strategy's `pause_if` rule"
                if calibration_pause_count
                else "the strategy's `pause_if` rule"
            )
            if entry_signal_count <= 0:
                st.warning(
                    "No trades were generated because no compiled portfolio order signal became true."
                    if is_portfolio
                    else "No trades were generated because the compiled entry signal never became true in the available data."
                )
            elif blocked_entry_count >= entry_signal_count:
                st.warning(
                    f"All {entry_signal_count} entry signals were blocked by {pause_source}. "
                    "Inspect the calibration overlap and the strategy pause logic."
                )
            else:
                st.warning(
                    f"{'Portfolio order' if is_portfolio else 'Entry'} signals were generated, "
                    "but no closed trades were produced. "
                    f"{blocked_entry_count} were blocked by {pause_source}. Check whether remaining "
                    "signals left pending orders, stayed open, or were blocked by sizing, "
                    "equity, margin, or risk rules."
                )
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Rows Tested", str(int(signal_diagnostics.get("rows", 0))))
            d2.metric("Portfolio Signals" if is_portfolio else "Entry Signals", str(entry_signal_count))
            d3.metric("Pause Signals", str(int(signal_diagnostics.get("pause_signals", 0))))
            d4.metric("Exit Signals", str(int(signal_diagnostics.get("exit_signals", 0))))

    if window_evaluation:
        st.subheader("Adaptive Calibration / Test Window")
        st.caption(
            (
                "All available history was fetched and compiled causally. Portfolio calibration "
                "runs a shadow ledger, freezes requested exposure statistics, resets positions "
                "and cash, and then simulates the selected window once."
                if bool(evaluation.get("portfolio_shadow_calibration", False))
                else
                "All available history was fetched and compiled causally before this window was "
                "selected. Calibration rows update adaptive features but block every entry path. "
                "Rows outside the selected window are omitted from portfolio execution, while "
                "their earlier causal feature history remains available. This does not train an "
                "LLM or hidden predictive model."
            )
        )
        render_evaluation_summary(evaluation)

    preview_header_col, suite_button_col = st.columns([0.72, 0.28], vertical_alignment="center")
    with preview_header_col:
        st.subheader("Performance Preview")
        st.caption("Compact overview only. Open Chart Suite for indicators, drawing tools, and detailed navigation.")
    with suite_button_col:
        if st.button(
            "Open Chart Suite",
            type="primary",
            use_container_width=True,
            key=f"open_chart_suite_{run_id}",
        ):
            st.session_state.chart_suite_open = True
            st.session_state.chart_suite_backtest_state = backtest_state
            st.session_state.chart_suite_origin_mode = st.session_state.get("workspace_mode")
            st.rerun()

    chart_left, chart_right = st.columns(2, gap="medium")
    with chart_left:
        with st.container(border=True):
            st.caption(f"{headline_label.upper()} EQUITY CURVE")
            st.plotly_chart(
                build_equity_figure(curve_df, compact=True),
                use_container_width=True,
                config={"displayModeBar": False, "scrollZoom": False, "displaylogo": False, "staticPlot": True},
                key=f"backtest_equity_{run_id}",
            )
    with chart_right:
        with st.container(border=True):
            st.caption(f"{headline_label.upper()} TRADE PREVIEW")
            st.plotly_chart(
                build_backtest_market_preview_figure(
                    all_data_df,
                    trades_df,
                    strategy,
                    backtester,
                ),
                use_container_width=True,
                config={"displayModeBar": False, "scrollZoom": False, "displaylogo": False, "staticPlot": True},
                key=f"backtest_market_{run_id}",
            )

    if not chat_mode:
        render_result_review_panel(run_id)

    with st.expander("Advanced Results", expanded=False):
        if isinstance(portfolio_state, dict):
            with st.expander("Portfolio Books and Orders", expanded=True):
                books = portfolio_state.get("books", {})
                if books:
                    book_frame = pd.DataFrame(
                        [
                            {"Book": name, **details}
                            for name, details in books.items()
                        ]
                    )
                    _render_safe_dataframe(book_frame)
                groups = portfolio_state.get("groups", {})
                if groups:
                    group_frame = pd.DataFrame(
                        [
                            {
                                "Group": name,
                                "Orders": len(details.get("order_ids", [])),
                                "Filled": len(details.get("filled_ids", [])),
                                "Filled notional": float(details.get("filled_notional", 0.0)),
                                "Activated at": details.get("activation_i"),
                                "Completed at": details.get("completed_i"),
                            }
                            for name, details in groups.items()
                        ]
                    )
                    _render_safe_dataframe(group_frame)
                orders = portfolio_state.get("orders", [])
                if orders:
                    order_frame = pd.DataFrame(orders)
                    preferred_columns = [
                        "id", "source_id", "group_id", "book", "side", "order_type",
                        "status", "submitted_i", "fill_i", "limit_price", "fill_price",
                        "filled_qty", "notional", "target_fraction",
                    ]
                    _render_safe_dataframe(
                        order_frame[
                            [column for column in preferred_columns if column in order_frame.columns]
                        ],
                        max_rows=300,
                        tail=True,
                    )

        with st.expander("Signal Diagnostics", expanded=True if int(metrics["total_trades"]) == 0 else False):
            _render_safe_dataframe(pd.DataFrame([signal_diagnostics]))

        with st.expander("Export CSV Files", expanded=False):
            c1, c2, c3 = st.columns(3)
            with c1:
                _download_dataframe_button(trades_df, "Download Trades CSV", f"{run_id}_trades.csv", f"download_trades_{run_id}")
            with c2:
                _download_dataframe_button(curve_df, "Download Equity CSV", f"{run_id}_equity_curve.csv", f"download_curve_{run_id}")
            with c3:
                _download_dataframe_button(results_df, "Download Comparisons CSV", f"{run_id}_comparisons.csv", f"download_comparisons_{run_id}")

        with st.expander("Trade List", expanded=False):
            if trades_df.empty:
                st.info("No closed trades were generated.")
            else:
                _render_safe_dataframe(trades_df, max_rows=300, tail=True, show_index=True)

        with st.expander("Drawdown Chart", expanded=False):
            st.plotly_chart(
                build_drawdown_figure(curve_df),
                use_container_width=True,
                key=f"backtest_drawdown_{run_id}",
            )

        with st.expander("Comparison Table", expanded=False):
            _render_safe_dataframe(results_df, max_rows=300, tail=True, show_index=True)

        with st.expander("Equity Curve Data", expanded=False):
            _render_safe_dataframe(curve_df, max_rows=300, tail=True, show_index=True)

        with st.expander("Strategy Card", expanded=False):
            render_strategy_card(
                best_item,
                prefix=f"backtest_best_{run_id}",
                show_deploy=True,
            )

        with st.expander("Execution Logs", expanded=False):
            logs_text = str(backtest_state.get("logs_text", "")).strip()
            if logs_text:
                st.code(logs_text)
            else:
                st.caption("No execution logs captured.")


def render_live_strategy_widget(deployment: dict):
    meta = deployment.get("meta", {}) or {}
    snapshot = deployment.get("snapshot", {}) or {}
    deployment_id = str(deployment.get("deployment_id", ""))
    strategy = snapshot.get("strategy") or {}
    results_df = snapshot.get("results_df", pd.DataFrame())
    all_data_df = snapshot.get("all_data_df", pd.DataFrame())
    trades_df = snapshot.get("trades_df", pd.DataFrame())
    curve_df = snapshot.get("curve_df", pd.DataFrame())
    final_state = snapshot.get("final_state", {}) or {}
    metrics = snapshot.get("metrics", {}) or {}
    signal_state = snapshot.get("signal_state", {}) or {}
    order_book = snapshot.get("order_book", {}) or {"bids": [], "asks": []}
    is_active = bool(meta.get("active", True))

    library_item = st.session_state.strategy_library.get(str(meta.get("library_id", "")))
    brief = library_item["brief"] if library_item is not None else build_strategy_brief(strategy)
    strategy_id = str(meta.get("strategy_id") or strategy.get("strategy_id") or "Strategy")
    product_id = str(meta.get("product_id") or snapshot.get("product_id") or "n/a")
    interval = str(meta.get("interval") or snapshot.get("interval") or "n/a")
    latest_price = float(snapshot.get("latest_price", np.nan))
    if not np.isfinite(latest_price):
        latest_price = float(final_state.get("mark_price", np.nan))
    spread_bps = float(snapshot.get("spread_bps", np.nan))
    eval_ms = float(snapshot.get("last_eval_duration_ms", np.nan))
    open_trade_count = int(final_state.get("open_trade_count", 0))
    signal_label = resolve_live_signal_label(
        bool(signal_state.get("entry_allowed", False)),
        bool(signal_state.get("pause_allowed", False)),
        bool(signal_state.get("exit_allowed", False)),
        open_trade_count,
    )
    connection_text = "CONNECTED" if snapshot.get("connected") else str(snapshot.get("status", "idle")).upper()
    deployed_timestamp = coinbase_live.format_iso_timestamp(meta.get("deployed_at"))
    price_change_24h_pct = float(snapshot.get("price_change_24h_pct", np.nan))

    chip_html = (
        f"<div class='pq-chip-row'>"
        f"<span class='pq-chip'>{product_id}</span>"
        f"<span class='pq-chip'>{interval}</span>"
        f"<span class='pq-chip'>{'ON' if is_active else 'OFF'}</span>"
        f"<span class='pq-chip'>{signal_label}</span>"
        f"<span class='pq-chip'>Return {float(metrics.get('total_return_pct', 0.0)):.1f}%</span>"
        f"<span class='pq-chip'>DD {float(metrics.get('max_drawdown_pct', 0.0)):.1f}%</span>"
        f"<span class='pq-chip'>Open {open_trade_count}</span>"
        f"</div>"
    )
    st.markdown(
        (
            "<div class='pq-card'>"
            f"<div class='pq-card-title'>{strategy_id}</div>"
            f"<div class='pq-card-copy'>{brief}</div>"
            f"{chip_html}"
            "</div>"
        ),
        unsafe_allow_html=True,
    )

    meta_col, action_col, remove_col = st.columns([0.56, 0.24, 0.2])
    with meta_col:
        st.caption(
            f"Deployed `{deployed_timestamp}` | Engine `{connection_text}` | "
            f"Portfolio `{meta.get('portfolio_name') or 'Unassigned'}`"
        )
    with action_col:
        next_active = st.toggle(
            "On",
            value=is_active,
            key=f"toggle_live_deployment_{deployment_id}",
        )
        if next_active != is_active:
            get_live_manager().set_active(deployment_id, next_active)
            st.rerun()
    with remove_col:
        if st.button("Remove", key=f"remove_live_deployment_{deployment_id}", use_container_width=True):
            get_live_manager().remove(deployment_id)
            st.rerun()

    if snapshot.get("error"):
        st.error(str(snapshot["error"]))

    with st.expander(f"Show {strategy_id} Details", expanded=False):
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Last Price", f"{latest_price:,.2f}" if np.isfinite(latest_price) else "n/a")
        a2.metric("Paper Equity", f"{float(metrics.get('final_equity', np.nan)):,.2f}")
        a3.metric("Open PnL", f"{float(final_state.get('open_pnl', 0.0)):,.2f}")
        a4.metric("Eval Latency", f"{eval_ms:.1f} ms" if np.isfinite(eval_ms) else "n/a")

        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Spread Bps", f"{spread_bps:.2f}" if np.isfinite(spread_bps) else "n/a")
        b2.metric("24h Change", f"{price_change_24h_pct:.2f}%" if np.isfinite(price_change_24h_pct) else "n/a")
        b3.metric("Trades Processed", str(int(snapshot.get("processed_trade_count", 0))))
        b4.metric("WS Messages", str(int(snapshot.get("processed_message_count", 0))))

        if not all_data_df.empty:
            chart_left, chart_right = st.columns(2, gap="large")
            with chart_left:
                st.plotly_chart(
                    build_live_price_figure(
                        all_data_df,
                        product_id,
                        interval,
                        trades_df,
                        final_state,
                    ),
                    use_container_width=True,
                    key=f"live_price_detail_{deployment_id}",
                )
            with chart_right:
                if curve_df.empty:
                    st.info("No live equity curve yet.")
                else:
                    st.plotly_chart(
                        build_equity_figure(curve_df),
                        use_container_width=True,
                        key=f"live_equity_detail_{deployment_id}",
                    )

        summary_left, summary_right = st.columns([1.1, 0.9], gap="large")
        with summary_left:
            signal_frame = pd.DataFrame(
                [
                    {"name": "entry_allowed", "value": bool(signal_state.get("entry_allowed", False))},
                    {"name": "pause_allowed", "value": bool(signal_state.get("pause_allowed", False))},
                    {"name": "exit_allowed", "value": bool(signal_state.get("exit_allowed", False))},
                    {"name": "setup_active", "value": bool(final_state.get("setup_active", False))},
                    {"name": "halted", "value": bool(final_state.get("halted", False))},
                    {"name": "used_margin", "value": float(final_state.get("used_margin", 0.0))},
                    {"name": "free_margin", "value": float(final_state.get("free_margin", 0.0))},
                    {"name": "evaluation_count", "value": int(snapshot.get("evaluation_count", 0))},
                    {"name": "last_message_time", "value": coinbase_live.format_iso_timestamp(snapshot.get("last_message_time"))},
                    {"name": "last_trade_time", "value": coinbase_live.format_iso_timestamp(snapshot.get("last_trade_time"))},
                ]
            )
            _render_safe_dataframe(signal_frame)
        with summary_right:
            open_trade_frame = pd.DataFrame(final_state.get("open_trades", []))
            if open_trade_frame.empty:
                st.info("No paper trades are currently open.")
            else:
                _render_safe_dataframe(open_trade_frame, max_rows=100, tail=True)

        book_left, book_right = st.columns(2, gap="large")
        with book_left:
            st.caption("Bids")
            _render_safe_dataframe(build_order_book_frame(order_book.get("bids", [])))
        with book_right:
            st.caption("Asks")
            _render_safe_dataframe(build_order_book_frame(order_book.get("asks", [])))

        st.markdown("**Closed Trades**")
        if trades_df.empty:
            st.info("No paper trades have closed in the current live window.")
        else:
            _render_safe_dataframe(trades_df.tail(30), show_index=True)

        if not results_df.empty:
            st.markdown("**Backtest Rule Table**")
            _render_safe_dataframe(results_df, max_rows=250, tail=True, show_index=True)

        if not all_data_df.empty:
            st.markdown("**Latest Market Data**")
            _render_safe_dataframe(all_data_df.tail(50), show_index=True)


@st.fragment(run_every="1s")
def render_live_deployment_queue():
    pending_items = sorted(
        list(st.session_state.get("pending_live_deployments", [])),
        key=lambda item: float(item.get("deploy_at_epoch", 0.0)),
    )
    if not pending_items:
        return

    now_epoch = time.time()
    waiting_items = []
    due_items = []
    for item in pending_items:
        if float(item.get("deploy_at_epoch", 0.0)) <= now_epoch:
            due_items.append(item)
        else:
            waiting_items.append(item)

    st.markdown("<div class='pq-section-subtitle'>Deployment Queue</div>", unsafe_allow_html=True)
    for item in waiting_items:
        remaining = max(0, int(np.ceil(float(item["deploy_at_epoch"]) - now_epoch)))
        queue_col, queue_meta_col = st.columns([0.74, 0.26])
        with queue_col:
            st.warning(
                f"`{item['source_label']}` is queued for `{item['product_id']}` / `{item['interval']}`."
            )
        with queue_meta_col:
            st.metric("Deploy In", f"{remaining}s")

    if not due_items:
        st.caption("Queued strategies are handed to the Coinbase WebSocket engine automatically.")
        return

    manager = get_live_manager()
    deployment_history = list(st.session_state.get("last_live_deployments", []))
    for item in due_items:
        deployment_id = manager.deploy_strategy(
            strategy_payload=item["strategy_payload"],
            product_id=item["product_id"],
            interval=item["interval"],
            candle_limit=int(item["candle_limit"]),
            order_book_depth=int(item["order_book_depth"]),
            source_label=item["source_label"],
            portfolio_name=item.get("portfolio_name", ""),
            library_id=item.get("library_id", ""),
        )
        increment_library_deployment_count(item.get("library_id", ""))
        deployment_history.insert(
            0,
            {
                **item,
                "deployment_id": deployment_id,
                "deployed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            },
        )

    st.session_state.last_live_deployments = deployment_history[:50]
    st.session_state.pending_live_deployments = waiting_items
    st.rerun()


def _deployment_signal_history(deployments: list[dict], product_id: str) -> pd.DataFrame:
    rows = []
    for deployment in deployments:
        meta = deployment.get("meta", {}) or {}
        if str(meta.get("product_id", "")).upper() != str(product_id).upper():
            continue
        snapshot = deployment.get("snapshot", {}) or {}
        all_data_df = snapshot.get("all_data_df", pd.DataFrame())
        if not isinstance(all_data_df, pd.DataFrame) or all_data_df.empty:
            continue
        strategy_name = str(meta.get("strategy_id", "Strategy"))
        for signal_col in ("entry_allowed", "pause_allowed", "exit_allowed"):
            if signal_col not in all_data_df.columns:
                continue
            signal_times = all_data_df.index[all_data_df[signal_col].fillna(False).astype(bool)]
            for ts in signal_times[-20:]:
                rows.append(
                    {
                        "time": pd.Timestamp(ts),
                        "product": product_id,
                        "strategy": strategy_name,
                        "signal": signal_col.replace("_allowed", ""),
                    }
                )
    if not rows:
        return pd.DataFrame(columns=["time", "product", "strategy", "signal"])
    frame = pd.DataFrame(rows).sort_values("time", ascending=False)
    return frame.head(80)


def render_live_asset_chart(product_id: str, deployments: list[dict], index: int):
    product_deployments = [
        item
        for item in deployments
        if str((item.get("meta", {}) or {}).get("product_id", "")).upper() == str(product_id).upper()
    ]
    active_deployments = [item for item in product_deployments if bool((item.get("meta", {}) or {}).get("active", True))]
    primary = next(
        (
            item for item in product_deployments
            if isinstance((item.get("snapshot", {}) or {}).get("all_data_df"), pd.DataFrame)
            and not (item.get("snapshot", {}) or {}).get("all_data_df").empty
        ),
        product_deployments[0] if product_deployments else None,
    )
    if primary is None:
        return

    meta = primary.get("meta", {}) or {}
    snapshot = primary.get("snapshot", {}) or {}
    interval = str(meta.get("interval") or snapshot.get("interval") or st.session_state.live_interval)
    all_data_df = snapshot.get("all_data_df", pd.DataFrame())

    st.subheader(f"{product_id} {interval}")
    if active_deployments:
        chip_text = " | ".join(
            f"{(item.get('meta', {}) or {}).get('strategy_id', 'Strategy')} "
            f"[{resolve_live_signal_label(bool((item.get('snapshot', {}) or {}).get('signal_state', {}).get('entry_allowed', False)), bool((item.get('snapshot', {}) or {}).get('signal_state', {}).get('pause_allowed', False)), bool((item.get('snapshot', {}) or {}).get('signal_state', {}).get('exit_allowed', False)), int(((item.get('snapshot', {}) or {}).get('final_state', {}) or {}).get('open_trade_count', 0)))}]"
            for item in active_deployments
        )
        st.caption(f"Live on this asset: {chip_text}")
    else:
        st.caption("No strategy is currently turned on for this asset.")

    candles = _live_candles_for_lightweight_chart(all_data_df, product_id, interval)
    markers = _live_signal_markers(product_deployments, product_id)
    render_lightweight_live_chart(
        chart_id=f"lw_live_{index}_{product_id.replace('-', '_')}",
        product_id=product_id,
        candles=candles,
        markers=markers,
    )

    with st.expander("Signal History", expanded=False):
        history = _deployment_signal_history(product_deployments, product_id)
        if history.empty:
            st.caption("No historical signals in the current live window.")
        else:
            _render_safe_dataframe(history, max_rows=100, tail=True)


def render_integrated_live_terminal():
    refresh_period = f"{int(st.session_state.live_refresh_seconds)}s" if st.session_state.live_auto_refresh else None

    @st.fragment(run_every=refresh_period)
    def _render():
        manager = get_live_manager()
        deployments = manager.snapshot_all()
        active_count = sum(1 for item in deployments if bool((item.get("meta", {}) or {}).get("active", True)))
        queued_count = len(st.session_state.get("pending_live_deployments", []))
        portfolio_count = len(st.session_state.get("portfolios", []))

        st.markdown("<div class='pq-section-title'>Live Terminal</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='pq-section-subtitle'>Run multiple Coinbase paper deployments side by side, then organize backtested strategies into execution portfolios.</div>",
            unsafe_allow_html=True,
        )

        stats_col_1, stats_col_2, stats_col_3 = st.columns(3)
        stats_col_1.metric("Live Strategies On", str(active_count))
        stats_col_2.metric("Queued", str(queued_count))
        stats_col_3.metric("Portfolios", str(portfolio_count))

        recent_deployments = st.session_state.get("last_live_deployments", [])[:5]
        if recent_deployments:
            recent_text = " | ".join(
                f"{item['source_label']} -> {item['product_id']}/{item['interval']} at {item['deployed_at_utc']}"
                for item in recent_deployments
            )
            st.caption(f"Recent deployments: {recent_text}")

        if not deployments:
            st.info(
                "No strategy is live yet. Backtest a strategy in the lab, click deploy, or deploy an entire portfolio."
            )
            if st.session_state.get("live_auto_refresh"):
                st.caption("The terminal is auto-refreshing and will populate as soon as a deployment goes live.")
        else:
            products = []
            for deployment in deployments:
                product_id = str((deployment.get("meta", {}) or {}).get("product_id", "")).upper()
                if product_id and product_id not in products:
                    products.append(product_id)

            chart_columns = st.columns(2, gap="large")
            for index, product_id in enumerate(products):
                with chart_columns[index % 2]:
                    render_live_asset_chart(product_id, deployments, index)

            st.markdown("<div class='pq-section-subtitle'>Strategy Workplace</div>", unsafe_allow_html=True)
            columns = st.columns(2, gap="large")
            for index, deployment in enumerate(deployments):
                with columns[index % 2]:
                    render_live_strategy_widget(deployment)

        render_portfolio_workbench()

    _render()


LEGACY_EDUCATION_CHAPTERS = [
    {
        "id": "rigour_1",
        "track": "Logic & Rigour",
        "title": "Discipline Means Determinism",
        "minutes": 5,
        "lesson": """
Trading discipline is not motivational intensity. It is the ability to define a decision
before the outcome is known, execute it consistently, and preserve an audit trail.

A deterministic rule produces the same action from the same inputs. “Buy when the chart
looks strong” is not deterministic. “Enter on the next bar after EMA 20 crosses above
EMA 50” is deterministic. Strictness makes a claim testable; testability makes learning possible.

The professional loop is: **hypothesis → exact rule → historical test → falsification attempt
→ controlled deployment → review**. Never rewrite the rule after seeing an inconvenient trade.
""",
        "takeaway": "Discipline is an executable specification, not a personality trait.",
        "question": "Which rule is mathematically auditable?",
        "choices": [
            "Buy when momentum feels convincing.",
            "Buy next bar when RSI crosses above 30; risk 0.5% of equity.",
            "Buy gold when the macro environment looks supportive.",
        ],
        "answer": 1,
        "explanation": "It defines the observable, threshold, event, timing, and risk before the outcome.",
    },
    {
        "id": "rigour_2",
        "track": "Logic & Rigour",
        "title": "Claims, Variables, and Falsification",
        "minutes": 6,
        "lesson": """
A strategy starts as a falsifiable claim: “After event X, return Y is unusually positive over
horizon Z after costs.” Define every noun. What is “after”? Which return? Which market session?
Which costs? What invalidates the claim?

Separate **parameters** chosen before testing from **observations** produced by testing.
Record the hypothesis, universe, timeframe, sample, execution convention, and success criterion.
If these move after results appear, you are fitting a story rather than testing a claim.

Prefer a simple rule that survives hostile tests over a complicated rule that explains the past perfectly.
""",
        "takeaway": "A useful hypothesis tells you in advance what evidence would prove it wrong.",
        "question": "What should be written before running the first backtest?",
        "choices": [
            "Only the expected profit.",
            "The hypothesis, sample, execution assumptions, costs, and rejection criterion.",
            "A list of indicators to optimize until one works.",
        ],
        "answer": 1,
        "explanation": "Pre-registration limits hindsight and makes the experiment interpretable.",
    },
    {
        "id": "rigour_3",
        "track": "Logic & Rigour",
        "title": "Time, Information, and Lookahead",
        "minutes": 6,
        "lesson": """
At every simulated decision, ask: **what was actually knowable at that instant?** A candle's
closing value is known only after the candle closes. A signal calculated from that close cannot
also receive that same closing fill. It must execute at a later available price.

Higher-timeframe candles require extra care: a weekly candle labelled Monday contains information
from the rest of that week. Data must be aligned by availability, not merely by its database label.

Other leakage channels include backward filling, centered rolling windows, revised datasets,
survivorship-biased universes, and selecting parameters using the final test set.
""",
        "takeaway": "Chronology is a hard invariant: information first, decision second, fill third.",
        "question": "A signal uses today's final close. What is the earliest defensible default fill?",
        "choices": ["Today's close", "The next bar's open", "Yesterday's open"],
        "answer": 1,
        "explanation": "The completed close cannot generate a decision early enough to guarantee that same close.",
    },
    {
        "id": "dsl_1",
        "track": "Complete DSL",
        "title": "Strategy Contract and Market Fields",
        "minutes": 7,
        "lesson": """
Every strategy is JSON with a `strategy_id`, a `direction`, `comparisons`, and action lists:
`entry_if`, `pause_if`, and `exit_if`. Use `execution_price_col` when the traded market must
be explicit. The schema can describe `long` or `short`; the current PocketQuant execution
engine is long-only, so a short-labelled payload must not be interpreted as a validated short simulation.

Market fields follow `(interval_asset_field)`, for example `(1d_GC=F_close)` or
`(15m_BTC-USD_volume)`. Supported intervals are `1m`, `5m`, `15m`, `30m`, `1h`, `4h`,
`1d`, `1w`, and `1mo`.

Lookback indicators append their period: `sma-50`, `ema-20`, `rsi-14`,
`bollingerupper-20`, `bollingermid-20`, `bollingerlower-20`, and `bollingerwidth-20`.
MACD fields are `macdline`, `macdsignal`, and `macdhist`. A `_kalman` suffix selects the
causally filtered version where supported.
""",
        "takeaway": "The field name is a typed address: timeframe, market, measurement.",
        "question": "Which field correctly names 14-period daily RSI for gold futures?",
        "choices": ["(GC=F_1d_rsi)", "(1d_GC=F_rsi-14)", "(1d_rsi-14_GC=F)"],
        "answer": 1,
        "explanation": "DSL fields are ordered interval, asset, then field with its required lookback.",
    },
    {
        "id": "dsl_2",
        "track": "Complete DSL",
        "title": "Expressions, History, and Reducers",
        "minutes": 8,
        "lesson": """
Fields may be combined with numeric literals and `+`, `-`, `*`, `/`. Parenthesized fields are
atomic values; square brackets group calculations. Add `.abs` to an evaluated scalar expression.

Historical syntax is `_n-z-ago`. A single point such as `_2-2-ago` is valid directly.
A range must be reduced with `.mean`, `.max`, `.min`, `.std`, `.change`, `.pct_change`,
or `.max%-N`. Example: `(1d_GC=F_close)_1-20-ago.max`.

`_all` uses all prior observations and requires a reducer or percentile. The engine shifts first,
so `(1d_GC=F_close)_all.max` excludes the current observation. Never use negative shifts.
""",
        "takeaway": "Every range must collapse to one number before it can be compared.",
        "question": "Which expression is a valid trailing 10-bar maximum excluding the current bar?",
        "choices": [
            "(1d_GC=F_close)_1-10-ago.max",
            "(1d_GC=F_close)_1-10-ago",
            "(1d_GC=F_close)_-10.max",
        ],
        "answer": 0,
        "explanation": "The positive historical range is reduced to one scalar with `.max`.",
    },
    {
        "id": "dsl_3",
        "track": "Complete DSL",
        "title": "Comparisons, Classes, and Events",
        "minutes": 8,
        "lesson": """
A comparison contains `id`, `class`, `field_a`, `operator`, `field_b`, and `cross`.
Operators are `==`, `<=`, `>=`, `=!`, `<`, and `>`. The result is a Boolean series.

Classes bundle comparisons for action logic. One comparison may belong to several comma-separated
classes, but every class referenced by an action must exist.

`cross: true` keeps only the transition from false to true. Use it sparingly—normally on one
comparison or at the grouped action level. `lookback_tolerance: n` keeps a condition eligible
when its original signal occurred recently, without recursively extending itself.
""",
        "takeaway": "Comparisons describe facts; classes give those facts reusable logical names.",
        "question": "Why use `cross: true` for EMA 20 > EMA 50?",
        "choices": [
            "To keep every bar while EMA 20 remains above EMA 50.",
            "To keep only the first false-to-true transition.",
            "To inspect future EMA values.",
        ],
        "answer": 1,
        "explanation": "Cross converts a persistent state into a discrete event.",
    },
    {
        "id": "dsl_4",
        "track": "Complete DSL",
        "title": "Actions: Entry, Pause, Exit",
        "minutes": 9,
        "lesson": """
`entry_if`, `pause_if`, and `exit_if` consume classes. Separate outer items are OR alternatives;
a nested list is an AND group. Thus `[["(1)_true", "(2)_true"], ["(3)_true"]]` means
`(1 AND 2) OR 3`.

Clauses can inspect Boolean history:
`(2)_true_1-5-ago_min-2` means class 2 was true at least twice in bars 1 through 5.
Modes are `min-N`, `max-N`, and `exact-N`.

The `_cross` flag applies a rising-edge rule to a whole action group. `_switch` requires every
referenced class to have reset false before the group may trigger again. Execution priority is
exit, then pause, then entry.
""",
        "takeaway": "Use nesting deliberately: outer OR, inner AND, then explicit time logic.",
        "question": "Which structure means classes 1 and 2 must both be true?",
        "choices": [
            "[\"(1)_true\", \"(2)_true\"]",
            "[[\"(1)_true\", \"(2)_true\"]]",
            "\"(1, 2)_false\"",
        ],
        "answer": 1,
        "explanation": "A nested list is one AND group; separate top-level clauses are alternatives.",
    },
    {
        "id": "dsl_5",
        "track": "Complete DSL",
        "title": "Runtime State and Active Conditions",
        "minutes": 8,
        "lesson": """
`active_conditions` evaluates the open strategy state. Available runtime variables include
`rt_equity`, `rt_cash`, `rt_used_margin`, `rt_free_margin`, `rt_margin_level`,
`rt_open_trades`, `rt_open_pnl`, `rt_realized_pnl`, `rt_avg_entry_price`,
`rt_bars_since_setup_entry`, and `rt_setup_active`.

Use `buy_if_all` / `buy_if_any` for controlled additions and `exit_if_all` / `exit_if_any`
for runtime exits. These conditions may combine runtime variables, numbers, and market fields.
They supplement—not replace—the ordinary entry and exit actions.

PocketQuant evaluates them from information available before the next execution bar opens.
""",
        "takeaway": "Signal logic describes the setup; runtime logic governs the position after entry.",
        "question": "Which variable measures how much capital remains after used margin?",
        "choices": ["rt_free_margin", "rt_open_trades", "rt_bars_since_setup_entry"],
        "answer": 0,
        "explanation": "`rt_free_margin` is equity less used margin.",
    },
    {
        "id": "risk_1",
        "track": "Risk & Backtesting",
        "title": "Risk Is a Distribution, Not a Stop",
        "minutes": 7,
        "lesson": """
A stop loss limits one path under assumed liquidity; it does not guarantee the fill. Portfolio risk
also includes gaps, correlation, leverage, concentration, operational failure, and regime change.

The DSL `risk_management` block supports `stop_loss_pct`, `take_profit_pct`,
`max_drawdown_pct`, `max_daily_loss_pct`, `max_weekly_loss_pct`, and
`max_monthly_loss_pct`. Trailing profit uses
`"trailing_tp": {"activate_at_pct": 3, "lock_in_pct": 1, "hard_tp_pct": 10}`;
`hard_tp_pct` is optional. Percentages are written as ordinary percentage numbers, so `3` means 3%.
Position size should be derived from a defined risk budget and stop distance—not from confidence.

Evaluate drawdown depth, drawdown duration, loss clustering, tail outcomes, and exposure alongside
return. A strategy that cannot be survived cannot compound.
""",
        "takeaway": "Risk management controls survival; it does not repair a strategy without edge.",
        "question": "Two highly correlated positions each risk 1%. What is the main hidden issue?",
        "choices": ["Their combined factor exposure may behave like one larger bet.", "Nothing; each is below 2%.", "Correlation only matters after profit."],
        "answer": 0,
        "explanation": "Nominal position count can conceal concentrated exposure to the same underlying driver.",
    },
    {
        "id": "risk_2",
        "track": "Risk & Backtesting",
        "title": "Backtests That Try to Disprove You",
        "minutes": 8,
        "lesson": """
Model commissions, spread, slippage, next-bar execution, and unavailable data. Separate development
data from untouched evaluation data. Use walk-forward testing when parameters are periodically updated.

Inspect stability across neighboring parameters, markets, and subperiods. A sharp isolated optimum is
often noise. Compare against simple benchmarks and report failed experiments, not only winners.

Statistical significance is not economic significance. Even a real gross effect may disappear after
turnover, capacity limits, taxes, latency, and implementation costs.
""",
        "takeaway": "A serious backtest is an adversarial experiment, not a marketing chart.",
        "question": "Which result is generally more credible?",
        "choices": [
            "One parameter value earns 80%; neighboring values lose money.",
            "A broad parameter region remains modestly profitable out of sample after costs.",
            "The best result among 10,000 unreported trials.",
        ],
        "answer": 1,
        "explanation": "Broad stability and untouched evidence reduce the probability of a fitted accident.",
    },
    {
        "id": "bonus_1",
        "track": "Market Structure",
        "title": "Adverse Selection and Execution",
        "minutes": 7,
        "lesson": """
Adverse selection occurs when your trade is more likely to fill precisely when the counterparty has
better short-term information. A passive buy order may fill because price is about to fall; a market
order pays spread and impact for immediacy.

Execution quality depends on spread, depth, volatility, queue position, order size, and latency.
The mid-price is not automatically tradable. Stops can gap, limit orders may not fill, and large orders
can move the market.

Backtests should distinguish a signal's theoretical price from the fill model used to monetize it.
""",
        "takeaway": "A forecast is not a profit until it survives the mechanics of execution.",
        "question": "Why can a passive limit order show deceptively attractive backtest fills?",
        "choices": ["Because fills may occur disproportionately before unfavorable moves.", "Because limit orders always remove risk.", "Because the spread is guaranteed profit."],
        "answer": 0,
        "explanation": "Being filled is information; the other side may be trading against a changing short-term state.",
    },
    {
        "id": "bonus_2",
        "track": "Market Structure",
        "title": "Where Strategy Ideas Come From",
        "minutes": 8,
        "lesson": """
Durable research begins with a mechanism, not an indicator search. Candidate mechanisms include
risk transfer, forced flows, institutional constraints, delayed information diffusion, behavioral
biases, liquidity provision, and compensation for bearing unpleasant risks.

Ask who is on the other side, why the pattern might persist, what capacity it has, and what would
cause it to decay. Then express the mechanism as the simplest measurable hypothesis.

Momentum, mean reversion, carry, value, and relative-value effects are families of hypotheses—not
automatic strategies. Implementation, costs, horizon, and regime determine whether an observed
effect is usable.
""",
        "takeaway": "An inefficiency needs a plausible source, a measurable expression, and a reason it persists.",
        "question": "What is the strongest starting point for strategy research?",
        "choices": ["Trying random indicator combinations", "A plausible market mechanism with a falsifiable prediction", "Choosing the asset with the best recent chart"],
        "answer": 1,
        "explanation": "Mechanism-led hypotheses are easier to test, challenge, and monitor for decay.",
    },
    {
        "id": "bonus_3",
        "track": "Market Structure",
        "title": "The Quant Research Protocol",
        "minutes": 6,
        "lesson": """
Finish with a repeatable protocol:

1. State the mechanism and falsifiable prediction.
2. Freeze data definitions, chronology, costs, and evaluation metrics.
3. Implement the simplest deterministic rule.
4. Test for leakage and accounting errors.
5. Challenge it across samples, parameters, regimes, and higher costs.
6. Use untouched data once.
7. Paper deploy with monitoring and predefined shutdown conditions.
8. Review deviations from process—not only profit and loss.

The goal is calibrated uncertainty. A quant does not eliminate judgment; a quant makes judgment
explicit, measurable, and accountable.
""",
        "takeaway": "Strict process converts uncertainty into evidence you can update responsibly.",
        "question": "When should shutdown conditions be defined?",
        "choices": ["Before deployment", "After the first large loss", "Only when the strategy stops making money"],
        "answer": 0,
        "explanation": "Predefined controls prevent outcome-driven improvisation under pressure.",
    },
]

# Kept outside the main app so the complete function reference can grow without
# obscuring the interface code.
EDUCATION_CHAPTERS = STRUCTURED_EDUCATION_CHAPTERS


def _education_completed_ids() -> set[str]:
    return set(st.session_state.get("education_completed_ids", []))


def _education_role_icon(role: str) -> bytes | None:
    icon_path = {
        "ai": AI_ICON_PATH,
        "code": CODE_ICON_PATH,
        "human": USER_ICON_PATH,
    }.get(str(role), USER_ICON_PATH)
    return _icon_bytes(icon_path)


def _render_course_markdown(content: str) -> None:
    """Render display equations separately so Markdown cannot expose TeX source."""
    parts = re.split(r"\$\$(.*?)\$\$", str(content or ""), flags=re.DOTALL)
    for index, part in enumerate(parts):
        cleaned = part.strip()
        if not cleaned:
            continue
        if index % 2:
            st.latex(cleaned)
        else:
            st.markdown(cleaned)


def _course_core_and_depth(chapter: dict) -> tuple[str, str]:
    lesson = str(chapter.get("lesson", "")).strip()
    explicit_core = str(chapter.get("core_lesson", "")).strip()
    if explicit_core:
        return explicit_core, lesson
    paragraphs = [part.strip() for part in lesson.split("\n\n") if part.strip()]
    if len(paragraphs) <= 3:
        return lesson, ""
    return "\n\n".join(paragraphs[:3]), "\n\n".join(paragraphs[3:])


def render_education_workspace():
    should_scroll_to_top = bool(st.session_state.pop("education_scroll_to_top", False))
    st.markdown('<div id="pq-education-workspace-top"></div>', unsafe_allow_html=True)
    if should_scroll_to_top:
        components.html(
            """
            <script>
            const target = window.parent.document.getElementById("pq-education-workspace-top");
            if (target) target.scrollIntoView({behavior: "instant", block: "start"});
            </script>
            """,
            height=0,
        )
    completed = _education_completed_ids()
    chapter_ids = [chapter["id"] for chapter in EDUCATION_CHAPTERS]
    selected_id = st.session_state.get("education_chapter_id", chapter_ids[0])
    if selected_id not in chapter_ids:
        selected_id = chapter_ids[0]
        st.session_state.education_chapter_id = selected_id
    chapter_index = chapter_ids.index(selected_id)
    chapter = EDUCATION_CHAPTERS[chapter_index]

    icon_col, title_col = st.columns([0.09, 0.91], vertical_alignment="center")
    with icon_col:
        role_icon = _education_role_icon(chapter.get("role", "human"))
        if role_icon:
            st.image(role_icon, width=54)
    with title_col:
        st.markdown("<div class='pq-section-title'>PocketQuant Quant Course</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='pq-section-subtitle'>From your first market idea to mathematics, rigorous backtesting, and defensible quantitative research.</div>",
            unsafe_allow_html=True,
        )
    st.warning(
        "Educational material only. Nothing in this curriculum is investment advice, a recommendation, "
        "or a promise of results. Examples exist solely to teach logic, research, and software concepts."
    )

    reference_query = st.session_state.get("education_reference_query", "").strip()
    if reference_query:
        query_tokens = reference_query.casefold().split()
        reference_matches = [
            entry for entry in EDUCATION_REFERENCE_ENTRIES
            if all(
                token in " ".join(str(value) for value in entry.values()).casefold()
                for token in query_tokens
            )
        ]
        with st.container(border=True):
            st.subheader("Mathematics and research lookup")
            if reference_matches:
                reference_options = {
                    f"{entry['name']} — {entry['kind']}": entry
                    for entry in reference_matches
                }
                selected_reference_label = st.selectbox(
                    "Matching functions",
                    list(reference_options),
                    key="education_reference_match",
                )
                selected_reference = reference_options[selected_reference_label]
                st.caption(selected_reference["kind"].upper())
                st.markdown(f"### `{selected_reference['name']}`")
                st.code(selected_reference["signature"], language=None)
                st.write(selected_reference["description"])
                st.markdown(selected_reference["usage"])
            else:
                st.info("No mathematics, risk, or research concept matches this search.")

    with st.container(border=True):
        st.caption(
            f"{chapter['track'].upper()} · {chapter['section'].upper()} · "
            f"CHAPTER {chapter_index + 1} · {chapter['minutes']} MIN"
        )
        st.header(chapter["title"])
        core_lesson, deep_lesson = _course_core_and_depth(chapter)
        _render_course_markdown(core_lesson)
        if deep_lesson:
            with st.expander("Optional depth", expanded=False):
                _render_course_markdown(deep_lesson)
        if chapter.get("dsl_example"):
            with st.expander("Work through the LiteScript example", expanded=False):
                st.code(chapter["dsl_example"], language="python")
        st.info(f"Memorize: {chapter['takeaway']}")
        objectives = chapter.get("objectives", [])
        if objectives:
            with st.expander("Can you explain it?", expanded=False):
                for objective in objectives:
                    st.markdown(f"- {objective}")
        exercises = chapter.get("exercises", [])
        if exercises:
            with st.expander("Practice", expanded=False):
                for exercise_index, exercise in enumerate(exercises, start=1):
                    level = str(exercise.get("level", "Exercise"))
                    st.markdown(
                        f"**{exercise_index}. {level}**  \n{exercise.get('prompt', '')}"
                    )
                st.markdown("#### Solutions and proof sketches")
                for exercise_index, exercise in enumerate(exercises, start=1):
                    st.markdown(f"**{exercise_index}.** {exercise.get('solution', '')}")

    chapter_links = chapter.get("chapter_links", [])
    if chapter_links:
        link_columns = st.columns(len(chapter_links))
        for link_column, (link_label, target_chapter_id) in zip(
            link_columns, chapter_links
        ):
            with link_column:
                if st.button(
                    link_label,
                    key=f"education_link_{chapter['id']}_{target_chapter_id}",
                    use_container_width=True,
                ):
                    st.session_state.pending_education_chapter_id = target_chapter_id
                    st.session_state.education_scroll_to_top = True
                    st.rerun()

    with st.container(border=True):
        chapter_is_complete = chapter["id"] in completed
        if st.button(
            "Completed" if chapter_is_complete else "Mark chapter as read",
            key=f"education_complete_{chapter['id']}",
            disabled=chapter_is_complete,
        ):
            completed.add(chapter["id"])
            st.session_state.education_completed_ids = sorted(completed)
            st.rerun()

    previous_col, next_col = st.columns(2)
    with previous_col:
        if st.button("Previous chapter", disabled=chapter_index == 0, use_container_width=True):
            st.session_state.pending_education_chapter_id = chapter_ids[chapter_index - 1]
            st.session_state.education_scroll_to_top = True
            st.rerun()
    with next_col:
        if st.button(
            "Next chapter",
            disabled=chapter_index == len(chapter_ids) - 1,
            use_container_width=True,
        ):
            st.session_state.pending_education_chapter_id = chapter_ids[
                chapter_index + 1
            ]
            st.session_state.education_scroll_to_top = True
            st.rerun()


def _litescript_education_completed_ids() -> set[str]:
    return set(st.session_state.get("litescript_education_completed_ids", []))


def _render_litescript_reference_catalogue(query: str = "") -> None:
    """Render the complete reference; search narrows it but is never required."""

    normalized_query = str(query or "").strip().casefold()
    entries = list(LITESCRIPT_REFERENCE_ENTRIES)
    if normalized_query:
        query_tokens = normalized_query.split()
        entries = [
            entry for entry in entries
            if all(
                token in " ".join(str(value) for value in entry.values()).casefold()
                for token in query_tokens
            )
        ]
    else:
        scopes = {
            "Features and indicators": {
                "Advanced feature", "Indicator", "OHLCV", "Expression",
                "Condition", "Condition modifier", "History",
            },
            "Portfolio and runtime": {
                "Portfolio state", "Runtime field", "Portfolio", "Order size",
                "Active action",
            },
            "Strategy language": {
                "Language", "Market", "Action", "Configuration", "Risk",
                "Compatibility",
            },
            "Everything": None,
        }
        selected_scope = st.selectbox(
            "Reference section",
            list(scopes),
            key="litescript_reference_scope",
            help="Every supported LiteScript surface is available here. Search is optional.",
        )
        accepted_kinds = scopes[selected_scope]
        if accepted_kinds is not None:
            entries = [entry for entry in entries if entry.get("kind") in accepted_kinds]

    feature_total = sum(
        entry.get("kind") == "Advanced feature"
        for entry in LITESCRIPT_REFERENCE_ENTRIES
    )
    indicator_total = sum(
        entry.get("kind") == "Indicator"
        for entry in LITESCRIPT_REFERENCE_ENTRIES
    )
    st.markdown("## Complete LiteScript reference")
    st.caption(
        f"{feature_total} advanced features and {indicator_total} indicators are documented. "
        "Browse the names below or use search to narrow the same complete catalogue."
    )

    if not entries:
        st.info(
            "No LiteScript statement, indicator, feature, runtime field, or portfolio "
            "function matches this search. Clear search to browse everything."
        )
        return

    available_categories = list(
        dict.fromkeys(str(entry.get("category") or entry["kind"]) for entry in entries)
    )
    preferred_categories = [
        "Candle measurements", "Rolling statistics", "Movement and distance",
        "Pivots and swings", "Trendlines and channels", "Levels and ranges",
        "Events and memory", "Gaps", "Indicator", "OHLCV", "Expression",
        "Condition", "Condition modifier", "History",
    ]
    category_order = [
        category for category in preferred_categories if category in available_categories
    ] + [
        category for category in available_categories if category not in preferred_categories
    ]
    for category in category_order:
        category_entries = sorted(
            (
                entry for entry in entries
                if str(entry.get("category") or entry["kind"]) == category
            ),
            key=lambda entry: str(entry["name"]).casefold(),
        )
        st.markdown(f"### {category} · {len(category_entries)}")
        for entry in category_entries:
            summary = f"{entry['name']} — {entry['description']}"
            with st.expander(summary, expanded=False):
                st.caption(str(entry["kind"]).upper())
                st.markdown("**Syntax**")
                st.code(str(entry["signature"]), language="python")
                st.markdown("**What it does**")
                st.write(str(entry["description"]))
                st.markdown("**How to use it**")
                st.markdown(str(entry["usage"]))
                example = str(entry.get("example") or "").strip()
                if example:
                    st.markdown("**Example**")
                    st.code(example, language="python")


def render_litescript_academy() -> None:
    """Render the independent W3-style LiteScript course and reference."""

    should_scroll_to_top = bool(
        st.session_state.pop("litescript_education_scroll_to_top", False)
    )
    st.markdown(
        '<div id="pq-litescript-academy-top"></div>',
        unsafe_allow_html=True,
    )
    if should_scroll_to_top:
        components.html(
            """
            <script>
            const target = window.parent.document.getElementById("pq-litescript-academy-top");
            if (target) target.scrollIntoView({behavior: "instant", block: "start"});
            </script>
            """,
            height=0,
        )

    chapter_ids = [chapter["id"] for chapter in LITESCRIPT_CHAPTERS]
    selected_id = st.session_state.get(
        "litescript_education_chapter_id", chapter_ids[0]
    )
    if selected_id not in chapter_ids:
        selected_id = chapter_ids[0]
        st.session_state.litescript_education_chapter_id = selected_id
    chapter_index = chapter_ids.index(selected_id)
    chapter = LITESCRIPT_CHAPTERS[chapter_index]
    completed = _litescript_education_completed_ids()

    st.markdown(
        "<div class='pq-section-title'>Learn LiteScript</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div class='pq-section-subtitle'>Write a working script immediately, then change and run each rule until you can build one from a blank editor.</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Language documentation and educational simulations only. Examples are not "
        "recommendations and do not imply future behavior."
    )

    reference_query = str(
        st.session_state.get("litescript_reference_query", "")
    ).strip()
    if reference_query or chapter["id"] == "reference_guide":
        with st.container(border=True):
            _render_litescript_reference_catalogue(reference_query)

    with st.container(border=True):
        st.caption(
            f"LITESCRIPT · {chapter['section'].upper()} · "
            f"LESSON {chapter_index + 1} OF {len(LITESCRIPT_CHAPTERS)} · "
            f"{chapter['minutes']} MIN"
        )
        st.header(chapter["title"])
        st.markdown(chapter["lesson"])
        starter = str(chapter.get("starter") or "").strip()
        if chapter.get("example"):
            if starter:
                st.markdown("### Coding exercise")
                st.code(starter, language="python")
                with st.expander("Reveal a compiling solution", expanded=False):
                    st.code(chapter["example"], language="python")
            else:
                st.markdown("### LiteScript example")
                st.code(chapter["example"], language="python")
            try_col, inspect_col = st.columns(2)
            with try_col:
                if st.button(
                    "Start exercise" if starter else "Try it in LiteScript",
                    key=f"litescript_try_{chapter['id']}",
                    type="primary",
                    use_container_width=True,
                ):
                    replace_litescript_editor_text(starter or chapter["example"])
                    st.session_state.pending_workspace_mode = "LiteScript"
                    st.rerun()
            with inspect_col:
                with st.popover("What will happen?"):
                    st.write(
                        "This copies the example into your LiteScript editor. You can read or "
                        "change it there, then press Run Backtest to perform the historical "
                        "simulation. Compile preview checks your code before a run."
                    )
        if chapter.get("takeaway"):
            st.info(f"Remember: {chapter['takeaway']}")

    chapter_is_complete = chapter["id"] in completed
    complete_col, progress_col = st.columns([0.42, 0.58], vertical_alignment="center")
    with complete_col:
        if st.button(
            "Completed" if chapter_is_complete else "Mark lesson as read",
            key=f"litescript_complete_{chapter['id']}",
            disabled=chapter_is_complete,
            use_container_width=True,
        ):
            completed.add(chapter["id"])
            st.session_state.litescript_education_completed_ids = sorted(completed)
            st.rerun()
    with progress_col:
        st.progress(
            len(completed) / len(LITESCRIPT_CHAPTERS),
            text=f"{len(completed)} of {len(LITESCRIPT_CHAPTERS)} lessons completed",
        )

    previous_col, next_col = st.columns(2)
    with previous_col:
        if st.button(
            "Previous lesson",
            key="litescript_previous_lesson",
            disabled=chapter_index == 0,
            use_container_width=True,
        ):
            st.session_state.litescript_education_chapter_id = chapter_ids[
                chapter_index - 1
            ]
            st.session_state.litescript_education_scroll_to_top = True
            st.rerun()
    with next_col:
        if st.button(
            "Next lesson",
            key="litescript_next_lesson",
            disabled=chapter_index == len(chapter_ids) - 1,
            use_container_width=True,
        ):
            st.session_state.litescript_education_chapter_id = chapter_ids[
                chapter_index + 1
            ]
            st.session_state.litescript_education_scroll_to_top = True
            st.rerun()
ensure_editor_state()
_autosave_cloud_workspace()

pending_education_chapter_id = st.session_state.pop("pending_education_chapter_id", None)
if pending_education_chapter_id:
    pending_education_chapter = next(
        (chapter for chapter in EDUCATION_CHAPTERS if chapter["id"] == pending_education_chapter_id),
        None,
    )
    if pending_education_chapter is not None:
        st.session_state.education_chapter_id = pending_education_chapter_id

pending_workspace_mode = st.session_state.pop("pending_workspace_mode", None)
workspace_options = billing_service.workspace_options_for_access_tier(
    _current_access_tier()
)
if st.session_state.get("workspace_mode") not in workspace_options:
    st.session_state.workspace_mode = (
        workspace_options[0] if workspace_options else "LiteScript"
    )
if pending_workspace_mode in workspace_options:
    st.session_state.workspace_mode = pending_workspace_mode

workspace_navigation_options = [*workspace_options, PROFILE_NAV_OPTION]
workspace_navigation = st.session_state.get("workspace_navigation")
if (
    workspace_navigation == PROFILE_NAV_OPTION
    or workspace_navigation not in workspace_navigation_options
    or workspace_navigation != st.session_state.workspace_mode
):
    st.session_state.workspace_navigation = st.session_state.workspace_mode

with st.container(key="workspace_mode_switch_shell"):
    st.segmented_control(
        "Workspace",
        options=workspace_navigation_options,
        format_func=_workspace_display_label,
        key="workspace_navigation",
        label_visibility="collapsed",
        on_change=_handle_workspace_navigation_change,
        width="content",
    )

if st.session_state.pop("_open_profile_settings", False):
    _profile_settings_dialog()

app_mode = st.session_state.workspace_mode
input_mode = "Strategy JSON" if app_mode == "DSL Coding" else app_mode

if st.session_state.get("chart_suite_open"):
    chart_origin_mode = st.session_state.get("chart_suite_origin_mode")
    if chart_origin_mode and app_mode != chart_origin_mode:
        st.session_state.chart_suite_open = False
        st.session_state.pop("chart_suite_backtest_state", None)
        st.session_state.pop("chart_suite_origin_mode", None)
    else:
        chart_suite_state = st.session_state.get("chart_suite_backtest_state")
        if chart_suite_state is None:
            chart_suite_state = st.session_state.get("last_backtest_state")
        render_backtest_chart_suite_workspace(chart_suite_state)
        st.stop()

with st.sidebar:
    cloud_profile = _cloud_profile()
    if cloud_profile is not None:
        account_label = (
            st.session_state.get("auth_display_name")
            or st.session_state.get("auth_email")
            or "Signed-in user"
        )
        st.caption(
            f"Signed in as **{account_label}**"
        )
        persistence_error = str(
            st.session_state.get("_cloud_persistence_error", "")
        ).strip()
        if persistence_error:
            st.warning("Cloud save is temporarily unavailable.")
            if st.button(
                "Retry cloud save",
                key="retry_cloud_workspace_save",
                use_container_width=True,
            ):
                _autosave_cloud_workspace()
                if not st.session_state.get("_cloud_persistence_error"):
                    st.rerun()
        else:
            saved_at = st.session_state.get("_cloud_last_saved_at")
            st.caption(f"Saved to Google Cloud{f' · {saved_at}' if saved_at else ''}")

        access_tier = _current_access_tier()
        if access_tier == billing_service.ACCESS_SUBSCRIBER:
            st.caption("Plan: **PocketQuant €6.99/month**")
            st.caption("Market data: **CoinAPI crypto only**")
            st.caption("Live Terminal: **not included**")
            _render_subscription_management()
        elif access_tier == billing_service.ACCESS_PREMIUM_PLUS:
            st.caption("Plan: **Premium+ · private beta**")
            st.caption("Market data: **Yahoo Finance**")
        elif access_tier == billing_service.ACCESS_BETA:
            st.caption("Plan: **Beta access**")
            st.caption("Market data: **Yahoo Finance available**")
        elif access_tier == billing_service.ACCESS_FREE:
            usage = _current_free_prompt_usage()
            st.caption("Plan: **Free preview**")
            st.caption(f"Prompts remaining: **{int(usage.get('remaining', 0))}/5**")

        if st.button("Sign out", key="sidebar_sign_out", use_container_width=True):
            _autosave_cloud_workspace()
            _sign_out_current_user()
            st.rerun()

    if app_mode == "Education":
        st.markdown("## Quant Course")
        st.text_input(
            "Search mathematics, risk, and research concepts",
            key="education_reference_query",
            placeholder="volatility, correlation, z-score, drawdown...",
        )
        education_completed = _education_completed_ids()
        education_total = len(EDUCATION_CHAPTERS)
        education_progress = len(education_completed) / education_total
        st.progress(
            education_progress,
            text=f"{len(education_completed)} of {education_total} chapters",
        )
        st.caption("Begin with Hello, Trader, then follow the chapters in order.")

        quick_nl, quick_dsl = st.columns(2)
        with quick_nl:
            if st.button("Hello, Trader", key="education_quick_nl", use_container_width=True):
                st.session_state.pending_education_chapter_id = "hello_trader"
                st.session_state.education_scroll_to_top = True
                st.rerun()
        with quick_dsl:
            if st.button("Research protocol", key="education_quick_dsl", use_container_width=True):
                st.session_state.pending_education_chapter_id = "research_protocol"
                st.session_state.education_scroll_to_top = True
                st.rerun()

        legend_columns = st.columns(3)
        for legend_column, role, label in zip(
            legend_columns,
            ("ai", "code", "human"),
            ("Describe", "LiteScript", "Research"),
        ):
            with legend_column:
                icon_path = _education_role_icon(role)
                if icon_path:
                    st.image(icon_path, width=28)
                st.caption(label)

        chapter_number_lookup = {
            chapter["id"]: index
            for index, chapter in enumerate(EDUCATION_CHAPTERS, start=1)
        }
        active_chapter_id = st.session_state.get("education_chapter_id")
        section_names = list(dict.fromkeys(chapter["section"] for chapter in EDUCATION_CHAPTERS))
        for section_name in section_names:
            section_chapters = [
                chapter for chapter in EDUCATION_CHAPTERS if chapter["section"] == section_name
            ]
            section_complete = sum(
                chapter["id"] in education_completed for chapter in section_chapters
            )
            section_has_active = any(
                chapter["id"] == active_chapter_id for chapter in section_chapters
            )
            with st.expander(
                f"{section_name} · {section_complete}/{len(section_chapters)}",
                expanded=section_has_active or section_name == "Start here",
            ):
                for education_chapter in section_chapters:
                    chapter_id = education_chapter["id"]
                    is_complete = chapter_id in education_completed
                    is_active = chapter_id == active_chapter_id
                    icon_column, button_column = st.columns(
                        [0.14, 0.86],
                        vertical_alignment="center",
                    )
                    with icon_column:
                        icon_path = _education_role_icon(
                            education_chapter.get("role", "human")
                        )
                        if icon_path:
                            st.image(icon_path, width=24)
                    with button_column:
                        status_mark = (
                            "✓" if is_complete else f"{chapter_number_lookup[chapter_id]:02d}"
                        )
                        if st.button(
                            f"{status_mark}  {education_chapter['title']}",
                            key=f"edu_nav_{chapter_id}",
                            type="primary" if is_active else "secondary",
                            use_container_width=True,
                        ):
                            st.session_state.pending_education_chapter_id = chapter_id
                            st.session_state.education_scroll_to_top = True
                            st.rerun()

        st.divider()
        total_minutes = sum(chapter["minutes"] for chapter in EDUCATION_CHAPTERS)
        st.caption(f"{education_total} chapters · about {total_minutes} minutes")
        with st.expander("Course controls", expanded=False):
            if st.button(
                "Reset course progress",
                key="education_reset_progress",
                use_container_width=True,
            ):
                st.session_state.education_completed_ids = []
                for education_chapter in EDUCATION_CHAPTERS:
                    st.session_state.pop(f"education_feedback_{education_chapter['id']}", None)
                st.rerun()
    elif app_mode == "Lite NL":
        st.markdown("## Lite NL Chats")
        if st.button(
            "New Chat",
            key="lite_nl_new_chat",
            type="primary",
            use_container_width=True,
        ):
            create_lite_nl_chat()
            st.rerun()
        for lite_chat in _lite_nl_chats():
            if not lite_chat.get("messages"):
                continue
            lite_chat_id = str(lite_chat.get("id", ""))
            is_active = lite_chat_id == st.session_state.get("active_lite_nl_chat_id")
            if st.button(
                str(lite_chat.get("title") or "Untitled Lite NL chat"),
                key=f"select_lite_nl_chat_{lite_chat_id}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state.active_lite_nl_chat_id = lite_chat_id
                st.session_state.last_backtest_state = lite_chat.get("last_backtest_state")
                st.rerun()
        st.caption(
            "The model writes readable LiteScript. The existing compiler and "
            "backtester remain the only execution path."
        )
    elif app_mode == "LiteScript Academy":
        st.markdown("## Learn LiteScript")
        st.text_input(
            "Filter the LiteScript reference (optional)",
            key="litescript_reference_query",
            placeholder="cross, trendline, event count, order group...",
        )
        if st.button(
            "Browse every LiteScript feature",
            key="litescript_browse_complete_reference",
            use_container_width=True,
        ):
            st.session_state.litescript_reference_query = ""
            st.session_state.litescript_education_chapter_id = "reference_guide"
            st.session_state.litescript_education_scroll_to_top = True
            st.rerun()
        lite_completed = _litescript_education_completed_ids()
        st.progress(
            len(lite_completed) / len(LITESCRIPT_CHAPTERS),
            text=(
                f"{len(lite_completed)} of {len(LITESCRIPT_CHAPTERS)} lessons completed"
            ),
        )
        if st.button(
            "Open LiteScript editor",
            key="academy_open_litescript",
            type="primary",
            use_container_width=True,
        ):
            st.session_state.pending_workspace_mode = "LiteScript"
            st.rerun()

        chapter_number_lookup = {
            chapter["id"]: index
            for index, chapter in enumerate(LITESCRIPT_CHAPTERS, start=1)
        }
        active_chapter_id = st.session_state.get(
            "litescript_education_chapter_id", "home"
        )
        section_names = list(
            dict.fromkeys(chapter["section"] for chapter in LITESCRIPT_CHAPTERS)
        )
        for section_name in section_names:
            section_chapters = [
                chapter for chapter in LITESCRIPT_CHAPTERS
                if chapter["section"] == section_name
            ]
            section_complete = sum(
                chapter["id"] in lite_completed for chapter in section_chapters
            )
            section_has_active = any(
                chapter["id"] == active_chapter_id
                for chapter in section_chapters
            )
            with st.expander(
                f"{section_name} · {section_complete}/{len(section_chapters)}",
                expanded=section_has_active or section_name == "Start here",
            ):
                for lite_chapter in section_chapters:
                    chapter_id = lite_chapter["id"]
                    is_complete = chapter_id in lite_completed
                    is_active = chapter_id == active_chapter_id
                    status_mark = (
                        "✓" if is_complete
                        else f"{chapter_number_lookup[chapter_id]:02d}"
                    )
                    if st.button(
                        f"{status_mark}  {lite_chapter['title']}",
                        key=f"lite_edu_nav_{chapter_id}",
                        type="primary" if is_active else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state.litescript_education_chapter_id = chapter_id
                        st.session_state.litescript_education_scroll_to_top = True
                        st.rerun()

        st.divider()
        total_minutes = sum(
            chapter["minutes"] for chapter in LITESCRIPT_CHAPTERS
        )
        st.caption(
            f"{len(LITESCRIPT_CHAPTERS)} lessons · about {total_minutes} minutes · "
            f"{len(LITESCRIPT_REFERENCE_ENTRIES)} reference entries"
        )
        with st.expander("Academy controls", expanded=False):
            if st.button(
                "Reset LiteScript progress",
                key="litescript_reset_progress",
                use_container_width=True,
            ):
                st.session_state.litescript_education_completed_ids = []
                st.rerun()
    elif app_mode == "LiteScript":
        st.markdown("## LiteScript Projects")
        if st.button(
            "New Project",
            key="litescript_new_project",
            use_container_width=True,
        ):
            create_litescript_project()
            st.rerun()

        for project in _litescript_projects():
            project_id = str(project.get("id", ""))
            project_title = str(project.get("title") or "Untitled LiteScript")
            is_active = project_id == st.session_state.get(
                "active_litescript_project_id"
            )
            if st.button(
                project_title,
                key=f"litescript_project_{project_id}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                select_litescript_project(project_id)
                st.rerun()

        active_project = _active_litescript_project()
        if active_project is not None:
            with st.expander("Project settings", expanded=False):
                project_title_input = st.text_input(
                    "Project name",
                    value=str(
                        active_project.get("title", "Untitled LiteScript")
                    ),
                    key=f"litescript_project_name_{active_project['id']}",
                )
                if (
                    project_title_input.strip()
                    and project_title_input.strip() != active_project.get("title")
                ):
                    active_project["title"] = project_title_input.strip()
                if len(_litescript_projects()) > 1 and st.button(
                    "Delete project",
                    key=f"litescript_delete_project_{active_project['id']}",
                    use_container_width=True,
                ):
                    deleted_id = active_project["id"]
                    st.session_state.litescript_projects = [
                        project for project in _litescript_projects()
                        if project.get("id") != deleted_id
                    ]
                    select_litescript_project(
                        st.session_state.litescript_projects[0]["id"]
                    )
                    st.rerun()
    elif app_mode == "DSL Coding":
        st.markdown("## Quant Script Projects")
        if st.button("New Project", key="dsl_new_project", use_container_width=True):
            create_dsl_project()
            st.rerun()

        for project in _dsl_projects():
            project_id = str(project.get("id", ""))
            project_title = str(project.get("title") or "Untitled strategy")
            is_active = project_id == st.session_state.get("active_dsl_project_id")
            if st.button(
                project_title,
                key=f"dsl_project_{project_id}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                select_dsl_project(project_id)
                st.rerun()

        active_project = _active_dsl_project()
        if active_project is not None:
            with st.expander("Project settings", expanded=False):
                project_title_input = st.text_input(
                    "Project name",
                    value=str(active_project.get("title", "Untitled strategy")),
                    key=f"dsl_project_name_{active_project['id']}",
                )
                if project_title_input.strip() and project_title_input.strip() != active_project.get("title"):
                    active_project["title"] = project_title_input.strip()
                if len(_dsl_projects()) > 1 and st.button(
                    "Delete project",
                    key=f"dsl_delete_project_{active_project['id']}",
                    use_container_width=True,
                ):
                    deleted_id = active_project["id"]
                    st.session_state.dsl_projects = [
                        project for project in _dsl_projects() if project.get("id") != deleted_id
                    ]
                    select_dsl_project(st.session_state.dsl_projects[0]["id"])
                    st.rerun()
    elif app_mode == "Research":
        st.markdown("## Research Questions")
        if st.button("New Research", key="research_new_chat", use_container_width=True):
            create_research_chat()
            st.rerun()
        for research_chat in _research_chats():
            if not research_chat.get("messages"):
                continue
            research_chat_id = str(research_chat.get("id", ""))
            is_active = research_chat_id == st.session_state.get("active_research_chat_id")
            if st.button(
                str(research_chat.get("title") or "Untitled research"),
                key=f"select_research_chat_{research_chat_id}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state.active_research_chat_id = research_chat_id
                st.rerun()
        st.caption(
            "Each answer preserves its exact Research DSL, event sample, and collected outcomes."
        )
    else:
        st.header("Configuration")

    if app_mode == "DSL Coding":
        user_prompt = DEFAULT_PROMPT
        strategy_json_text = st.session_state.strategy_json_text
    elif app_mode == "LiteScript":
        user_prompt = ""
        strategy_json_text = st.session_state.litescript_text
    elif app_mode == "Natural Language":
        strategy_json_text = ""
        st.subheader("Chats")
        if st.button("New Chat", use_container_width=True):
            create_nl_chat()
        chat_history = [chat for chat in _nl_chats() if _nl_chat_has_content(chat)]
        for chat in chat_history:
            chat_id = chat.get("id", "")
            title = str(chat.get("title") or "Untitled chat")
            button_type = "primary" if chat_id == st.session_state.get("active_nl_chat_id") else "secondary"
            if st.button(title, key=f"select_nl_chat_{chat_id}", type=button_type, use_container_width=True):
                st.session_state.active_nl_chat_id = chat_id
                st.session_state.last_backtest_state = chat.get("last_backtest_state")
                st.rerun()
        if chat_history:
            st.caption("Select a chat to continue refining it.")
        user_prompt = st.session_state.user_prompt_text
    elif app_mode == "Lite NL":
        user_prompt = ""
        strategy_json_text = ""
    elif app_mode == "Research":
        user_prompt = ""
        strategy_json_text = ""
    elif app_mode == "Live Terminal":
        user_prompt = st.session_state.user_prompt_text
        strategy_json_text = ""
        st.caption("Live Terminal is crypto-only for now and uses Coinbase public market data.")
    else:
        user_prompt = st.session_state.user_prompt_text
        strategy_json_text = ""

    if app_mode == "Live Terminal":
        with st.expander("Live Deployment", expanded=False):
            st.text_input("Coinbase Product ID", key="live_product_id")
            st.selectbox("Live Interval", options=list(SUPPORTED_LIVE_INTERVALS), key="live_interval")
            st.slider("Live Candle Lookback", min_value=120, max_value=350, key="live_candle_limit")
            st.slider("Order Book Depth", min_value=5, max_value=25, key="live_order_book_depth")
            st.slider("Live UI Refresh", min_value=1, max_value=30, key="live_refresh_seconds")
            st.toggle("Auto Refresh Live Terminal", key="live_auto_refresh")
            st.caption(
                "Deploy buttons use this Coinbase product and interval. "
                "The live engine remaps the selected strategy to the target market."
            )

    run_button = False


retry_button = False
nl_inline_status = None
if app_mode == "DSL Coding":
    editor_col, copilot_col = st.columns([1.75, 1.1], gap="large")
    with editor_col:
        strategy_json_text = render_strategy_editor()
        _save_active_dsl_project()
        test_window_start, test_window_end = tuple(st.session_state.test_window_percent)
        split_label = (
            f"Adaptive calibration · {int(st.session_state.calibration_percent)}% · "
            f"Test {int(test_window_start)}%–{int(test_window_end)}%"
            if st.session_state.calibration_enabled
            else f"Calibration off · Test {int(test_window_start)}%–{int(test_window_end)}%"
        )
        with st.expander(split_label, expanded=False):
            render_evaluation_controls("dsl")
        run_button = st.button(
            "Run Backtest",
            type="primary",
            use_container_width=True,
            key="dsl_run_backtest",
        )
    with copilot_col:
        render_dsl_copilot(st.session_state.strategy_json_text)
elif app_mode == "LiteScript":
    editor_col, compiler_col = st.columns([1.75, 1.0], gap="large")
    with editor_col:
        strategy_json_text = render_litescript_editor()
        test_window_start, test_window_end = tuple(
            st.session_state.test_window_percent
        )
        split_label = (
            f"Adaptive calibration · {int(st.session_state.calibration_percent)}% · "
            f"Test {int(test_window_start)}%–{int(test_window_end)}%"
            if st.session_state.calibration_enabled
            else (
                f"Calibration off · Test {int(test_window_start)}%–"
                f"{int(test_window_end)}%"
            )
        )
        with st.expander(split_label, expanded=False):
            render_evaluation_controls("litescript")
        run_button = st.button(
            "Run Backtest",
            type="primary",
            use_container_width=True,
            key="litescript_run_backtest",
        )
    with compiler_col:
        render_litescript_compiler_panel(st.session_state.litescript_text)
elif app_mode == "Natural Language":
    nl_inline_status = render_natural_language_chat_workspace()
elif app_mode == "Lite NL":
    render_lite_nl_workspace()
elif app_mode == "Research":
    render_research_workspace()
elif app_mode == "Education":
    render_education_workspace()
elif app_mode == "LiteScript Academy":
    render_litescript_academy()


action = None
if run_button:
    action = "run"
elif st.session_state.get("pending_result_review_retry"):
    action = "retry"
elif st.session_state.get("pending_saved_backtest_restore"):
    action = "restore"
elif st.session_state.get("pending_nl_chat_message"):
    action = "run"
elif retry_button:
    action = "retry"


if action is not None:
    effective_input_mode = (
        input_mode if action == "run" else "Natural Language"
    )
    free_request = (
        effective_input_mode == "Natural Language"
        and action != "restore"
        and _current_access_tier() == billing_service.ACCESS_FREE
    )
    if free_request:
        try:
            claimed_usage = billing_service.claim_free_nl_prompt(
                str(st.session_state.get("auth_uid", ""))
            )
        except Exception:
            st.session_state.pending_result_review_retry = False
            _restore_free_preview_tutorial_step()
            append_nl_chat_message(
                "assistant",
                "Free prompts are temporarily unavailable. Your idea was not sent; "
                "please try again shortly.",
            )
            _finish_backtest_action(action)
            _autosave_cloud_workspace()
            st.rerun()
        st.session_state._free_prompt_usage = claimed_usage
        st.session_state._free_usage_loaded_at = time.time()
        if not bool(claimed_usage.get("allowed")):
            st.session_state.pending_result_review_retry = False
            _restore_free_preview_tutorial_step()
            append_nl_chat_message(
                "assistant",
                "Your five free prompts are complete. Your chats and results remain "
                "saved, and you can continue by unlocking the full workspace below.",
            )
            _finish_backtest_action(action)
            _autosave_cloud_workspace()
            st.rerun()

    status = (
        nl_inline_status
        if effective_input_mode == "Natural Language" and nl_inline_status is not None
        else st.status(
            "Turning your idea into a backtest..." if free_request else "Running backtest...",
            expanded=False,
        )
    )
    generated_strategy: dict | None = None
    backtest_result: dict | None = None

    try:
        was_result_review_retry = bool(st.session_state.get("pending_result_review_retry"))
        st.session_state.pending_result_review_retry = False
        restore_request = (
            st.session_state.get("pending_saved_backtest_restore")
            if action == "restore"
            else None
        )
        status.write(
            "Loading the saved rules."
            if action == "restore"
            else "Reading your idea."
            if free_request
            else "Loading backtester module."
        )
        backtester = load_backtester_module()

        if action == "restore":
            restore_summary = (
                restore_request.get("summary")
                if isinstance(restore_request, dict)
                else None
            )
            if not isinstance(restore_summary, dict) or not isinstance(
                restore_summary.get("strategy"), dict
            ):
                raise RuntimeError("The saved result does not contain a restorable rule definition.")
            strategy_payload = copy.deepcopy(restore_summary["strategy"])
            generated_strategy = {
                "strategy_payload": strategy_payload,
                "generated_strategy_json": strategy_payload,
                "raw_response_text": serialize_payload_for_display(strategy_payload),
            }
        elif effective_input_mode == "LiteScript":
            status.write(
                "Validating the LiteScript rules."
            )
            strategy_payload = compile_litescript(
                strategy_json_text,
                validate=True,
            )
            st.session_state.litescript_compiled_strategy = copy.deepcopy(
                strategy_payload
            )
            _save_active_litescript_project()
            generated_strategy = {
                "strategy_payload": strategy_payload,
                "generated_strategy_json": strategy_payload,
                "raw_response_text": serialize_payload_for_display(
                    strategy_payload
                ),
            }
        elif effective_input_mode == "Strategy JSON":
            status.write("Parsing strategy JSON.")
            strategy_payload = json.loads(strategy_json_text)
            generated_strategy = {
                "strategy_payload": strategy_payload,
                "generated_strategy_json": strategy_payload,
                "raw_response_text": serialize_payload_for_display(strategy_payload),
            }
        else:
            selected_model = (
                DEFAULT_LLM_MODEL
                if free_request
                else st.session_state.selected_llm_model
            )
            selected_reasoning_effort = (
                DEFAULT_REASONING_EFFORT
                if free_request
                else st.session_state.selected_reasoning_effort
            )
            capability_mode = (
                CAPABILITY_ADVANCED
                if free_request
                else str(
                    st.session_state.get(
                        "strategy_capability_mode",
                        CAPABILITY_NORMAL,
                    )
                )
            )
            if action == "retry":
                status.write(
                    "Applying your change to the fixed rules."
                    if free_request
                    else (
                        "Regenerating the strategy from feedback with OpenAI "
                        f"using {selected_model} ({selected_reasoning_effort})."
                    )
                )
                if was_result_review_retry:
                    review_text = st.session_state.retry_feedback_text
                    prompt_to_send = build_nl_chat_prompt(review_text)
                    append_nl_chat_message("user", review_text)
                    memory_context = build_strategy_memory_context(_strategy_memory_items())
                    if memory_context:
                        prompt_to_send = f"{memory_context}\n\n{prompt_to_send}"
                else:
                    prompt_to_send = build_retry_prompt(
                        st.session_state.user_prompt_text,
                        st.session_state.retry_feedback_text,
                        _strategy_memory_items(),
                    )
            else:
                status.write(
                    "Turning your idea into fixed rules."
                    if free_request
                    else (
                        "Generating one strategy from natural language with OpenAI "
                        f"using {selected_model} ({selected_reasoning_effort})."
                    )
                )
                prompt_to_send = user_prompt
            generated_strategy = request_strategy(
                backtester,
                prompt_to_send,
                selected_model,
                selected_reasoning_effort,
                capability_mode=capability_mode,
            )

        if generated_strategy is None:
            raise RuntimeError("Strategy generation did not return a result.")

        strategy_payload = generated_strategy["generated_strategy_json"]
        if action == "restore":
            saved_evaluation = restore_summary.get("evaluation", {})
            evaluation_config = normalize_evaluation_config(
                calibration_enabled=bool(
                    saved_evaluation.get("calibration_enabled", True)
                ),
                calibration_percent=int(
                    saved_evaluation.get(
                        "calibration_percent", DEFAULT_CALIBRATION_PERCENT
                    )
                ),
                test_window=(
                    int(saved_evaluation.get("test_start_percent", 1)),
                    int(saved_evaluation.get("test_end_percent", 100)),
                ),
            )
        else:
            evaluation_config = (
                normalize_evaluation_config()
                if free_request
                else current_evaluation_config()
            )
        calibration_text = (
            f"first {evaluation_config['calibration_percent']}% calibration"
            if evaluation_config["calibration_enabled"]
            else "calibration disabled"
        )
        status.write(
            "Rebuilding the historical result and Chart Suite."
            if action == "restore"
            else "Testing the rules on historical prices."
            if free_request
            else (
                "Fetching and compiling full history, then simulating the selected "
                f"{evaluation_config['test_start_percent']}%–"
                f"{evaluation_config['test_end_percent']}% window ({calibration_text})."
            )
        )
        backtest_result = run_strategy_backtest(
            backtester,
            strategy_payload,
            evaluation_config=evaluation_config,
            market_data_fetcher=(
                market_data_router.market_data_fetcher_for_access_tier(
                    backtester,
                    _current_access_tier(),
                )
            ),
        )

        status.update(label="Backtest completed.", state="complete")
        if free_request:
            _complete_free_preview_tutorial_step()

        if action != "restore":
            remember_strategy_iteration(
                action=action,
                base_prompt=(
                    st.session_state.user_prompt_text
                    if effective_input_mode == "Natural Language"
                    else "LiteScript"
                    if effective_input_mode == "LiteScript"
                    else "Strategy JSON"
                ),
                improvement_request=st.session_state.retry_feedback_text if action == "retry" else "",
                strategy_payload=backtest_result["strategy"],
                metrics=backtest_result["metrics"],
            )
        restored_run_id = (
            str(restore_request.get("run_id", "saved"))
            if isinstance(restore_request, dict)
            else ""
        )
        persist_backtest_state(
            run_id=restored_run_id or int(time.time() * 1000),
            input_mode=effective_input_mode,
            **backtest_result,
        )
        if effective_input_mode == "Natural Language":
            result_metrics = backtest_result["metrics"]
            evaluation = backtest_result["evaluation"]
            calibration_summary = (
                f"first {int(evaluation['calibration_percent'])}% used for adaptive calibration; "
                if evaluation.get("calibration_enabled")
                else "adaptive calibration disabled; "
            )
            drawdown_pct = float(result_metrics["max_drawdown_pct"])
            result_lead = (
                "Historical stress test failed for this rule set."
                if drawdown_pct <= -50.0
                else "Backtest complete."
            )
            assistant_text = (
                f"{result_lead} Selected "
                f"{int(evaluation['test_start_percent'])}%–"
                f"{int(evaluation['test_end_percent'])}% data window "
                f"({calibration_summary}return "
                f"{float(result_metrics['total_return_pct']):.2f}%, drawdown "
                f"{drawdown_pct:.2f}%, trades "
                f"{int(result_metrics['total_trades'])})."
            )
            backtest_state_copy = copy.deepcopy(st.session_state.last_backtest_state)
            if action == "restore":
                _attach_restored_backtest(restored_run_id, backtest_state_copy)
            else:
                append_nl_chat_message(
                    "assistant",
                    assistant_text,
                    strategy_payload=backtest_result["strategy"],
                    backtest_state=backtest_state_copy,
                )
                _active_nl_chat()["last_backtest_state"] = backtest_state_copy
            st.session_state._nl_scroll_to_result_run_id = str(
                backtest_state_copy.get("run_id", "")
            )
            _finish_backtest_action(action)
            _autosave_cloud_workspace()
        sync_strategy_library_from_backtest_state(st.session_state.last_backtest_state)
        if effective_input_mode == "Natural Language":
            st.rerun()

    except InvestmentAdviceSafetyError as exc:
        status.update(label="Request blocked.", state="error")
        if effective_input_mode == "Natural Language":
            if free_request:
                _restore_free_preview_tutorial_step()
            append_nl_chat_message("assistant", str(exc))
            _finish_backtest_action(action)
            _autosave_cloud_workspace()
            st.rerun()
        st.error(str(exc))
    except QuantScriptError as exc:
        status.update(label="LiteScript could not compile.", state="error")
        st.error(
            "**LiteScript error**\n\n"
            f"{exc}\n\n"
            "No market data was fetched and no backtest was run. Fix the named "
            "line, then use Compile preview or Run Backtest again."
        )
    except json.JSONDecodeError as exc:
        status.update(label="Backtest failed.", state="error")
        failure_message = build_strategy_failure_message([f"Invalid strategy JSON: {exc}"])
        if effective_input_mode == "Natural Language":
            if free_request:
                _restore_free_preview_tutorial_step()
            append_nl_chat_message("assistant", failure_message)
            _finish_backtest_action(action)
            _autosave_cloud_workspace()
            st.rerun()
        st.error(failure_message)
    except ModuleNotFoundError as exc:
        status.update(label="Backtest failed.", state="error")
        missing_name = getattr(exc, "name", None) or str(exc)
        if missing_name == "yfinance":
            dependency_error = (
                "Missing dependency: `yfinance`. Install it with `python -m pip install yfinance`."
            )
        else:
            dependency_error = f"Missing dependency: {missing_name}"
        failure_message = build_strategy_failure_message([dependency_error])
        if effective_input_mode == "Natural Language":
            if free_request:
                _restore_free_preview_tutorial_step()
            append_nl_chat_message("assistant", failure_message)
            _finish_backtest_action(action)
            _autosave_cloud_workspace()
            st.rerun()
        st.error(failure_message)
    except Exception as exc:
        status.update(label="Backtest failed.", state="error")
        failure_message = build_strategy_failure_message([str(exc)])

        if effective_input_mode == "Natural Language":
            if free_request:
                _restore_free_preview_tutorial_step()
            invalid_strategy = (
                generated_strategy.get("generated_strategy_json")
                if isinstance(generated_strategy, dict)
                else None
            )
            append_nl_chat_message(
                "assistant",
                failure_message,
                strategy_payload=invalid_strategy,
            )
            _finish_backtest_action(action)
            _autosave_cloud_workspace()
            st.rerun()

        st.error(failure_message)
        if generated_strategy:
            with st.expander("Generated Strategy", expanded=True):
                generated_payload = generated_strategy.get("generated_strategy_json")
                if generated_payload is not None:
                    st.json(generated_payload)
                elif generated_strategy.get("raw_response_text"):
                    st.code(generated_strategy["raw_response_text"], language="json")

if st.session_state.get("last_backtest_state") is not None:
    sync_strategy_library_from_backtest_state(st.session_state.last_backtest_state)

if (
    app_mode in {"DSL Coding", "LiteScript"}
    and st.session_state.get("last_backtest_state") is not None
):
    render_backtest_results(st.session_state.last_backtest_state)

if app_mode == "Live Terminal":
    if not _can_access_live_terminal():
        st.error("Live Terminal is not available for subscription accounts.")
        st.stop()
    render_live_deployment_queue()
    render_integrated_live_terminal()

_autosave_cloud_workspace()
st.caption(f"Frontend file: {Path(__file__).name}")
