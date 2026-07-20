import contextlib
import copy
import importlib
import io
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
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
import dsl_editor_assistant
from education_curriculum import (
    EDUCATION_CHAPTERS as STRUCTURED_EDUCATION_CHAPTERS,
    REFERENCE_ENTRIES as EDUCATION_REFERENCE_ENTRIES,
)


DEFAULT_PROMPT = (
    "go long once when rsi goes to normal coming from underbought "
    "use stop loss at 4 percent and a trailing take profit activating at 2 percent"
)
ACCESS_GATE_ENABLED = False
DEFAULT_BETA_ACCESS_CODE = "betatest731"
AI_ICON_PATH = Path(__file__).resolve().parent / "assets" / "ai-icon.png"
USER_ICON_PATH = Path(__file__).resolve().parent / "assets" / "user-icon.png"
CODE_ICON_PATH = Path(__file__).resolve().parent / "assets" / "code-icon.png"

STRATEGY_TEMPLATES = {
    "RSI Recovery": {
        "strategy_id": "rsi_recovery_long",
        "direction": "long",
        "comparisons": [
            {
                "id": 1,
                "class": "1",
                "field_a": "(15m_GC=F_rsi-14)",
                "operator": "<=",
                "field_b": 30,
                "cross": False,
            },
            {
                "id": 2,
                "class": "2",
                "field_a": "(15m_GC=F_rsi-14)",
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
                "field_a": "(15m_GC=F_ema-9)",
                "operator": ">",
                "field_b": "(15m_GC=F_ema-21)",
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
                "field_a": "(15m_GC=F_close)",
                "operator": ">",
                "field_b": "(15m_GC=F_sma-50)",
                "cross": False,
            },
            {
                "id": 2,
                "class": "2",
                "field_a": "(15m_GC=F_rsi-14)",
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
                "field_a": "(15m_GC=F_ema-9)",
                "operator": ">",
                "field_b": "(15m_GC=F_ema-21)",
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
                "(15m_GC=F_close) <= rt_avg_entry_price - 5",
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
                "field_a": "(15m_GC=F_rsi-14)",
                "operator": "<=",
                "field_b": 30,
                "cross": False,
            },
            {
                "id": 2,
                "class": "2",
                "field_a": "(15m_GC=F_rsi-14)",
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
STRATEGY_VARIANT_OPTIONS = (1, 3, 7)
DEFAULT_STRATEGY_VARIANT_COUNT = 1
DEFAULT_LIVE_PRODUCT_ID = "BTC-USD"
DEFAULT_LIVE_INTERVAL = "15m"
DEFAULT_LIVE_REFRESH_SECONDS = 2
DEFAULT_LIVE_CANDLE_LIMIT = 300
DEFAULT_LIVE_ORDER_BOOK_DEPTH = 10
MAX_STRATEGY_ITERATION_MEMORY = 7
SUPPORTED_LIVE_INTERVALS = tuple(coinbase_live.COINBASE_INTERVAL_TO_PANDAS_FREQ.keys())
DEFAULT_PORTFOLIO_NAMES = ("Core", "Momentum", "Mean Reversion")


st.set_page_config(page_title="PocketQuant Backtester", layout="wide")


def render_access_gate():
    if not ACCESS_GATE_ENABLED:
        return

    expected_code = os.getenv("POCKETQUANT_ACCESS_CODE", DEFAULT_BETA_ACCESS_CODE)
    if not expected_code:
        return

    if st.session_state.get("beta_access_granted"):
        return

    st.title("PocketQuant Beta")
    st.caption("Enter the beta access code to continue.")
    submitted_code = st.text_input("Access code", type="password", key="beta_access_code_input")
    if st.button("Enter", type="primary", key="beta_access_code_submit"):
        if submitted_code.strip() == expected_code:
            st.session_state.beta_access_granted = True
            st.rerun()
        else:
            st.error("Invalid access code.")
    st.stop()


render_access_gate()
st.title("PocketQuant Backtesting Terminal")
st.markdown(
    """
    <style>
    :root {
        --pq-ink: #0f172a;
        --pq-muted: #6b6b6b;
        --pq-line: #dedede;
        --pq-surface: #ffffff;
        --pq-surface-soft: #f7f7f7;
        --pq-accent: #111111;
        --pq-accent-hover: #000000;
        --pq-radius: 14px;
        --pq-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 8px 24px rgba(15, 23, 42, 0.045);
    }
    html, body, [class*="css"] {
        font-family: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        color: var(--pq-ink);
    }
    .stApp {
        background: #f6f6f6;
    }
    [data-testid="stHeader"] {
        background: rgba(246, 246, 246, 0.9);
        backdrop-filter: blur(12px);
        border-bottom: 1px solid rgba(226, 232, 240, 0.75);
    }
    [data-testid="stAppViewContainer"] > .main .block-container {
        max-width: 1440px;
        padding-top: 4.75rem;
        padding-bottom: 4rem;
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
        border-color: #cbd5e1;
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.08);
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
        background: rgba(255, 255, 255, 0.96);
        box-shadow: var(--pq-shadow);
    }
    [data-testid="stMetric"] {
        background: var(--pq-surface-soft);
        border: 1px solid #edf2f7;
        border-radius: 12px;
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
        min-height: 2.35rem;
        border: 1px solid #d4d4d4;
        border-radius: 10px;
        background: #eeeeee;
        color: #111111;
        font-weight: 650;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        transition: all 140ms ease;
    }
    .stButton > button:hover,
    .stDownloadButton > button:hover {
        border-color: #b8b8b8;
        background: #e4e4e4;
        color: #000000;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.07);
    }
    .stButton > button[kind="primary"] {
        border-color: #c8c8c8;
        background: #e8e8e8;
        color: #111111;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.07);
    }
    .stButton > button[kind="primary"]:hover {
        border-color: #a9a9a9;
        background: #dddddd;
        color: #000000;
    }
    .stButton > button p,
    .stDownloadButton > button p {
        color: inherit !important;
        font-weight: inherit;
    }
    [class*="st-key-edu_nav_"] {
        margin-bottom: -0.3rem;
    }
    [class*="st-key-edu_nav_"] .stButton > button {
        min-height: 2rem;
        justify-content: flex-start;
        padding: 0.3rem 0.55rem;
        border: 0;
        border-radius: 6px;
        background: transparent;
        box-shadow: none;
        color: #333333;
    }
    [class*="st-key-edu_nav_"] .stButton > button:hover {
        border: 0;
        background: #eeeeee;
        box-shadow: none;
    }
    [class*="st-key-edu_nav_"] .stButton > button[kind="primary"] {
        border-left: 3px solid #111111;
        border-radius: 3px 6px 6px 3px;
        background: #e8e8e8;
        color: #000000;
        box-shadow: none;
    }
    [class*="st-key-edu_nav_"] .stButton > button p {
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
        border-color: #cbd5e1 !important;
        border-radius: 10px !important;
        background: #ffffff !important;
        box-shadow: none !important;
    }
    [data-testid="stTextInput"] input:focus,
    [data-testid="stTextArea"] textarea:focus {
        border-color: var(--pq-accent) !important;
        box-shadow: 0 0 0 3px rgba(0, 0, 0, 0.08) !important;
    }
    [data-testid="stExpander"] {
        border: 1px solid var(--pq-line);
        border-radius: 12px;
        background: rgba(255, 255, 255, 0.82);
        overflow: hidden;
    }
    [data-testid="stExpander"] summary {
        font-weight: 650;
        color: #334155;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.3rem;
        padding: 0.25rem;
        border-radius: 12px;
        background: #eef2f6;
    }
    .stTabs [data-baseweb="tab"] {
        height: 2.35rem;
        padding: 0 0.9rem;
        border-radius: 9px;
        color: var(--pq-muted);
        font-weight: 650;
    }
    .stTabs [aria-selected="true"] {
        background: #ffffff;
        color: var(--pq-ink);
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.10);
    }
    [data-testid="stDialog"] > div {
        border-radius: 18px;
        border: 1px solid var(--pq-line);
        box-shadow: 0 24px 70px rgba(15, 23, 42, 0.18);
    }
    [data-testid="stDataFrame"],
    [data-testid="stPlotlyChart"] {
        border-radius: 10px;
        overflow: hidden;
    }
    [data-testid="stAlert"] {
        border-radius: 12px;
        border-width: 1px;
    }
    code, pre {
        border-radius: 10px !important;
    }
    .pq-lab-grid {
        display: grid;
        gap: 0.8rem;
    }
    .st-key-workspace_mode_switch_shell {
        position: fixed;
        top: 0.55rem;
        left: 50%;
        z-index: 1000001;
        width: min(38rem, calc(100vw - 8rem));
        max-width: 38rem;
        padding: 0.35rem 0.45rem;
        margin: 0;
        border: 1px solid var(--pq-line);
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.94);
        backdrop-filter: blur(10px);
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
        transform: translateX(-50%);
    }
    .st-key-workspace_mode_switch_shell [data-testid="stSegmentedControl"] {
        margin: 0;
    }
    .st-key-nl_chat_model_bar {
        position: fixed;
        top: 4.15rem;
        left: 50%;
        z-index: 1000000;
        width: min(14rem, calc(100vw - 2rem));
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
        border: 1px solid #d4d4d4;
        border-radius: 999px;
        background: rgba(238, 238, 238, 0.96);
        color: #111111;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.07);
    }
    [class*="st-key-nl_chat_history_"] {
        max-height: calc(100vh - 8.75rem);
        min-height: 24rem;
        margin-top: -0.2rem;
        padding: 2.55rem 0.35rem 0.35rem 0;
        overscroll-behavior: contain;
        scrollbar-gutter: stable;
    }
    [class*="st-key-nl_chat_history_"]::-webkit-scrollbar {
        width: 8px;
    }
    [class*="st-key-nl_chat_history_"]::-webkit-scrollbar-thumb {
        border: 2px solid transparent;
        border-radius: 999px;
        background: #c8c8c8;
        background-clip: padding-box;
    }
    @media (max-width: 900px) {
        [data-testid="stAppViewContainer"] > .main .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
            padding-top: 4.5rem;
        }
        .st-key-workspace_mode_switch_shell {
            top: 0.45rem;
            width: calc(100vw - 1rem);
            max-width: none;
        }
        .st-key-nl_chat_model_bar {
            top: 4rem;
            width: min(13rem, calc(100vw - 1rem));
        }
        [class*="st-key-nl_chat_history_"] {
            min-height: 18rem;
            max-height: calc(100vh - 8.25rem);
            padding-top: 2.4rem;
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
    import backtester_v5

    return importlib.reload(backtester_v5)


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
    if "selected_prompt_theme" not in st.session_state:
        st.session_state.selected_prompt_theme = DEFAULT_EDITOR_THEME
    if "selected_llm_model" not in st.session_state:
        st.session_state.selected_llm_model = DEFAULT_LLM_MODEL
    if "selected_reasoning_effort" not in st.session_state:
        st.session_state.selected_reasoning_effort = DEFAULT_REASONING_EFFORT
    if "selected_strategy_variant_count" not in st.session_state:
        st.session_state.selected_strategy_variant_count = DEFAULT_STRATEGY_VARIANT_COUNT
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
    if "workspace_mode" not in st.session_state:
        st.session_state.workspace_mode = "DSL Coding"
    if "education_completed_ids" not in st.session_state:
        st.session_state.education_completed_ids = []
    if "education_chapter_id" not in st.session_state:
        st.session_state.education_chapter_id = "welcome_trader"


def load_template_into_state(template_name: str):
    text = pretty_json(STRATEGY_TEMPLATES[template_name])
    replace_strategy_editor_text(text)


def replace_strategy_editor_text(text: str):
    normalized_text = str(text).strip()
    if normalized_text:
        normalized_text = pretty_json(json.loads(normalized_text))
    st.session_state.strategy_json_text = normalized_text
    st.session_state.strategy_json_version += 1


def clear_dsl_copilot_state():
    st.session_state.dsl_copilot_messages = []
    st.session_state.dsl_copilot_input_version += 1


def _strategy_memory_items() -> list[dict]:
    items = st.session_state.get("strategy_iteration_memory", [])
    return items if isinstance(items, list) else []


def clear_strategy_iteration_memory():
    st.session_state.strategy_iteration_memory = []


def ai_chat_avatar():
    return str(AI_ICON_PATH) if AI_ICON_PATH.exists() else None


def user_chat_avatar():
    return str(USER_ICON_PATH) if USER_ICON_PATH.exists() else None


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
    if not isinstance(messages, list) or len(messages) < 2:
        return

    repaired = []
    changed = False
    for message in messages:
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


def classify_strategy_failure(error) -> dict:
    detail = str(error or "Unknown error").strip()
    lowered = detail.lower()

    categories = [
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


def request_strategy_variants(
    backtester,
    prompt_to_send: str,
    variant_count: int,
    model_name: str,
    reasoning_effort: str,
    advanced_features: bool = False,
) -> list[dict]:
    normalized_variant_count = int(variant_count)
    if normalized_variant_count < 1:
        raise ValueError("Strategy variant count must be at least 1.")

    def request_one(index: int) -> dict:
        request_prompt = prompt_to_send
        strategy_payload = None
        generated_strategy_json = None
        selected_system_prompt = backtester.system_prompt
        if advanced_features:
            from feature_system_prompt import advanced_system_prompt
            selected_system_prompt = advanced_system_prompt(selected_system_prompt)
        for attempt in range(2):
            strategy_payload = backtester.request_strategy_from_llm(
                request_prompt,
                selected_system_prompt,
                model_name=model_name,
                reasoning_effort=reasoning_effort,
            )
            generated_strategy_json = backtester.parse_strategy_payload(strategy_payload)
            try:
                generated_strategy_json = backtester.validate_strategy_contract(
                    generated_strategy_json
                )
                break
            except (TypeError, ValueError) as exc:
                if attempt >= 1:
                    raise
                request_prompt = (
                    f"{prompt_to_send}\n\n"
                    "Your previous strategy JSON failed PocketQuant DSL validation.\n"
                    f"Validation error: {exc}\n\n"
                    "Return a corrected full JSON object. Preserve the user's intent, but ensure "
                    "every class referenced by entry_if, pause_if, and exit_if is defined in "
                    "comparisons.class. Do not confuse comparison IDs with class IDs.\n\n"
                    "Invalid JSON:\n"
                    f"{json.dumps(generated_strategy_json, ensure_ascii=False)}"
                )
        return {
            "variant_index": index,
            "label": f"Strategy {index}",
            "strategy_payload": strategy_payload,
            "generated_strategy_json": generated_strategy_json,
            "raw_response_text": serialize_payload_for_display(strategy_payload),
            "error": None,
        }

    if normalized_variant_count == 1:
        return [request_one(1)]

    variant_results: list[dict] = [None] * normalized_variant_count
    max_workers = min(normalized_variant_count, 4)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_index = {
            executor.submit(request_one, variant_index): variant_index
            for variant_index in range(1, normalized_variant_count + 1)
        }
        for future in as_completed(future_to_index):
            variant_index = future_to_index[future]
            try:
                variant_results[variant_index - 1] = future.result()
            except Exception as exc:
                variant_results[variant_index - 1] = {
                    "variant_index": variant_index,
                    "label": f"Strategy {variant_index}",
                    "strategy_payload": None,
                    "generated_strategy_json": None,
                    "raw_response_text": "",
                    "error": str(exc),
                }

    return variant_results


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

        fig.add_trace(
            go.Scatter(
                x=entry_times,
                y=trades_df["entry_price"],
                mode="markers",
                marker={"symbol": "triangle-up", "size": 10, "color": "#16a34a"},
                name="Entries",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=exit_times,
                y=trades_df["exit_price"],
                mode="markers",
                marker={"symbol": "triangle-down", "size": 10, "color": "#dc2626"},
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
    variant_results = backtest_state.get("variant_results", [])

    for variant in variant_results:
        strategy_payload = variant.get("strategy") or variant.get("generated_strategy_json")
        metrics = variant.get("metrics")
        curve_df = variant.get("curve_df")
        trades_df = variant.get("trades_df")
        if variant.get("error") or strategy_payload is None or metrics is None or curve_df is None or trades_df is None:
            continue

        library_id = f"{run_id}_{int(variant['variant_index'])}"
        existing = strategy_library.get(library_id)
        deployed_count = int(existing.get("deployed_count", 0)) if isinstance(existing, dict) else 0
        item = build_strategy_library_item(
            library_id=library_id,
            source_label=variant.get("label", "Strategy"),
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
        st.dataframe(item["trades_df"].tail(20), use_container_width=True)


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
                    st.dataframe(member_frame, use_container_width=True, hide_index=True)


def run_strategy_variant_backtest(backtester, strategy_payload) -> dict:
    logs_buffer = io.StringIO()
    with contextlib.redirect_stdout(logs_buffer):
        strategy, results_df, all_data_df = backtester.build_backtest_inputs(strategy_payload)

    with contextlib.redirect_stdout(logs_buffer):
        trades_df, curve_df = backtester.run_backtest(all_data_df, strategy_payload=strategy)

    return {
        "strategy": strategy,
        "results_df": results_df,
        "all_data_df": all_data_df,
        "trades_df": trades_df,
        "curve_df": curve_df,
        "metrics": compute_metrics(trades_df, curve_df, backtester.START_EQUITY),
        "logs_text": logs_buffer.getvalue().strip(),
    }


def rank_strategy_variants(variant_results: list[dict]) -> list[dict]:
    def sort_key(variant: dict) -> tuple[float, float, float, float]:
        metrics = variant["metrics"]
        return (
            float(metrics["total_return_pct"]),
            float(metrics["max_drawdown_pct"]),
            -float(metrics.get("equity_volatility_pct", 0.0)),
            float(metrics["final_equity"]),
        )

    return sorted(variant_results, key=sort_key, reverse=True)


def compute_prompt_robustness_score(variant_results: list[dict], winner_variant_index: int) -> dict:
    if len(variant_results) <= 1:
        return {
            "score": 0.0,
            "return_consistency_pct": 0.0,
            "drawdown_consistency_pct": 0.0,
            "volatility_consistency_pct": 0.0,
            "per_variant_scores": {winner_variant_index: 100.0},
            "summary": "A single-variant run does not provide a robustness sample, so the confidence stays at 0.",
        }

    winner_variant = next(
        (
            variant
            for variant in variant_results
            if variant.get("variant_index") == winner_variant_index and variant.get("metrics") is not None
        ),
        None,
    )
    if winner_variant is None:
        raise ValueError("Selected variant metrics are missing.")

    winner_metrics = winner_variant["metrics"]
    winner_return = float(winner_metrics["total_return_pct"])
    winner_drawdown_abs = abs(float(winner_metrics["max_drawdown_pct"]))
    winner_volatility = max(float(winner_metrics.get("equity_volatility_pct", 0.0)), 0.0)

    return_components: list[float] = []
    drawdown_components: list[float] = []
    volatility_components: list[float] = []
    variant_scores: list[float] = []
    per_variant_scores = {winner_variant_index: 100.0}

    for variant in variant_results:
        variant_index = int(variant["variant_index"])
        if variant_index == winner_variant_index:
            continue

        metrics = variant.get("metrics")
        if variant.get("error") or metrics is None:
            return_component = 0.0
            drawdown_component = 0.0
            volatility_component = 0.0
        else:
            return_gap = max(0.0, winner_return - float(metrics["total_return_pct"])) / max(abs(winner_return), 5.0)
            drawdown_gap = max(
                0.0,
                abs(float(metrics["max_drawdown_pct"])) - winner_drawdown_abs,
            ) / max(winner_drawdown_abs, 5.0)
            volatility_gap = max(
                0.0,
                float(metrics.get("equity_volatility_pct", 0.0)) - winner_volatility,
            ) / max(winner_volatility, 1.0)

            return_component = float(np.exp(-1.8 * return_gap))
            drawdown_component = float(np.exp(-1.3 * drawdown_gap))
            volatility_component = float(np.exp(-1.1 * volatility_gap))

        variant_score = (
            (0.5 * return_component)
            + (0.3 * drawdown_component)
            + (0.2 * volatility_component)
        )
        return_components.append(return_component)
        drawdown_components.append(drawdown_component)
        volatility_components.append(volatility_component)
        variant_scores.append(variant_score)
        per_variant_scores[variant_index] = float(variant_score * 100.0)

    overall_score = float(np.mean(variant_scores) * 100.0) if variant_scores else 0.0
    return_consistency_pct = float(np.mean(return_components) * 100.0) if return_components else 0.0
    drawdown_consistency_pct = float(np.mean(drawdown_components) * 100.0) if drawdown_components else 0.0
    volatility_consistency_pct = float(np.mean(volatility_components) * 100.0) if volatility_components else 0.0

    return {
        "score": overall_score,
        "return_consistency_pct": return_consistency_pct,
        "drawdown_consistency_pct": drawdown_consistency_pct,
        "volatility_consistency_pct": volatility_consistency_pct,
        "per_variant_scores": per_variant_scores,
        "summary": (
            "0 means the selected variant looks isolated versus the rest of the sample. "
            "100 means the tested variants delivered nearly identical return, drawdown, and volatility."
        ),
    }


def build_variant_summary_frame(
    variant_results: list[dict],
    winner_variant_index: int | None,
    per_variant_scores: dict[int, float] | None = None,
) -> pd.DataFrame:
    rows = []
    score_lookup = per_variant_scores or {}

    for variant in sorted(variant_results, key=lambda item: int(item["variant_index"])):
        metrics = variant.get("metrics") or {}
        strategy_payload = variant.get("strategy") or variant.get("generated_strategy_json") or {}
        strategy_id = ""
        if isinstance(strategy_payload, dict):
            strategy_id = str(strategy_payload.get("strategy_id", ""))

        is_winner = winner_variant_index is not None and int(variant["variant_index"]) == int(winner_variant_index)
        rows.append(
            {
                "Variant": variant["label"],
                "Status": "Highest simulated return" if is_winner else ("Failed" if variant.get("error") else "OK"),
                "Strategy ID": strategy_id,
                "Total Return %": metrics.get("total_return_pct", np.nan),
                "Max Drawdown %": metrics.get("max_drawdown_pct", np.nan),
                "Equity Volatility %": metrics.get("equity_volatility_pct", np.nan),
                "Sharpe": metrics.get("sharpe", np.nan),
                "Win Rate %": metrics.get("win_rate_pct", np.nan),
                "Trades": metrics.get("total_trades", np.nan),
                "Similarity to Selected Variant": score_lookup.get(int(variant["variant_index"]), np.nan),
                "Error": variant.get("error", ""),
            }
        )

    return pd.DataFrame(rows)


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
                        "symbol": "triangle-up",
                        "size": 8,
                        "color": "#089981",
                        "line": {"width": 0, "color": "#089981"},
                    },
                    hovertemplate="Entry<br>%{x}<br>%{y:,.2f}<extra></extra>",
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
                        "symbol": "triangle-down",
                        "size": 8,
                        "color": exit_colors,
                        "line": {"width": 0, "color": "#f23645"},
                    },
                    hovertemplate="Exit<br>%{x}<br>%{y:,.2f}<extra></extra>",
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
                            f"Entry price: {float(trade.entry_price):.2f}",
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
                            f"Exit price: {float(trade.exit_price):.2f}",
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
                        "symbol": "triangle-up",
                        "size": 11,
                        "color": "#16a34a",
                        "line": {"width": 1, "color": "#14532d"},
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
                        "symbol": "triangle-down",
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
    max_points: int = 1200,
) -> dict:
    price_col = _resolve_primary_price_column(all_data_df, backtester, strategy)
    if price_col is None:
        raise ValueError("Could not find a primary close column to render the chart suite.")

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
    visible_index = set(range(first_visible_i, len(all_data_df)))
    if isinstance(trades_df, pd.DataFrame) and not trades_df.empty:
        for trade in trades_df.itertuples(index=False):
            entry_i = int(trade.entry_i)
            exit_i = int(trade.exit_i)
            pnl_net = float(getattr(trade, "pnl_net_approx", trade.pnl_raw))
            if entry_i in visible_index:
                markers.append(
                    {
                        "time": _lw_time(all_data_df.index[entry_i]),
                        "position": "belowBar",
                        "color": "#16a34a",
                        "shape": "arrowUp",
                        "text": f"E {int(trade.trade_id)}",
                    }
                )
            if exit_i in visible_index:
                markers.append(
                    {
                        "time": _lw_time(all_data_df.index[exit_i]),
                        "position": "aboveBar",
                        "color": "#16a34a" if pnl_net >= 0 else "#dc2626",
                        "shape": "arrowDown",
                        "text": f"X {int(trade.trade_id)}",
                    }
                )

    return {
        "strategyId": str(strategy.get("strategy_id", "Strategy")),
        "priceName": _series_label(price_col, primary_prefix),
        "candles": candles,
        "markers": markers,
        "priceOverlays": price_overlays,
        "indicators": indicators[:8],
    }


def render_lightweight_backtest_suite(payload: dict, *, component_key: str):
    payload_json = json.dumps(payload)
    components.html(
        f"""
        <div id="suite-{component_key}" class="pq-suite">
          <div class="suite-toolbar">
            <div>
              <div class="suite-title"></div>
              <div class="suite-subtitle">Candles, trade markers, indicators, and drawing tools</div>
            </div>
            <div class="tool-row">
              <button data-tool="pan" class="active">Pan</button>
              <button data-tool="select">Select</button>
              <button data-tool="hline">H-Line</button>
              <button data-tool="trend">Trend</button>
              <button data-tool="rect">Box</button>
              <button data-tool="undo">Undo</button>
              <button data-tool="delete">Delete</button>
              <button data-tool="clear">Clear All</button>
            </div>
          </div>
          <div class="suite-body">
            <div class="suite-chart-wrap">
              <div id="main-chart-{component_key}" class="main-chart"></div>
              <canvas id="draw-layer-{component_key}" class="draw-layer"></canvas>
            </div>
            <div class="suite-side">
              <div class="side-title">Price Overlays</div>
              <div id="overlay-controls-{component_key}"></div>
              <div class="side-title">Indicator Panes</div>
              <div id="indicator-controls-{component_key}"></div>
            </div>
          </div>
          <div id="indicator-panes-{component_key}" class="indicator-panes"></div>
        </div>
        <script src="https://unpkg.com/lightweight-charts@4.2.3/dist/lightweight-charts.standalone.production.js"></script>
        <script>
        const payload = {payload_json};
        const root = document.getElementById("suite-{component_key}");
        root.querySelector(".suite-title").textContent = payload.strategyId + " | " + payload.priceName;
        const mainEl = document.getElementById("main-chart-{component_key}");
        const overlay = document.getElementById("draw-layer-{component_key}");
        const chart = LightweightCharts.createChart(mainEl, {{
          width: mainEl.clientWidth,
          height: 560,
          layout: {{ background: {{ color: "#ffffff" }}, textColor: "#243d55" }},
          grid: {{ vertLines: {{ color: "#eef2f7" }}, horzLines: {{ color: "#eef2f7" }} }},
          timeScale: {{ timeVisible: true, secondsVisible: false }},
          crosshair: {{ mode: LightweightCharts.CrosshairMode.Normal }}
        }});
        const candles = chart.addCandlestickSeries({{
          upColor: "#16a34a", downColor: "#dc2626",
          borderUpColor: "#16a34a", borderDownColor: "#dc2626",
          wickUpColor: "#16a34a", wickDownColor: "#dc2626"
        }});
        candles.setData(payload.candles || []);
        candles.setMarkers(payload.markers || []);

        const overlayControls = document.getElementById("overlay-controls-{component_key}");
        (payload.priceOverlays || []).forEach((item, idx) => {{
          const series = chart.addLineSeries({{ color: item.color, lineWidth: 2, visible: idx < 4 }});
          series.setData(item.data);
          const label = document.createElement("label");
          label.innerHTML = `<input type="checkbox" ${{idx < 4 ? "checked" : ""}}> <span style="color:${{item.color}}">${{item.name}}</span>`;
          label.querySelector("input").addEventListener("change", (event) => series.applyOptions({{ visible: event.target.checked }}));
          overlayControls.appendChild(label);
        }});

        const panes = document.getElementById("indicator-panes-{component_key}");
        const indicatorControls = document.getElementById("indicator-controls-{component_key}");
        (payload.indicators || []).forEach((item) => {{
          const pane = document.createElement("div");
          pane.className = "indicator-pane";
          panes.appendChild(pane);
          const indChart = LightweightCharts.createChart(pane, {{
            width: pane.clientWidth,
            height: 150,
            layout: {{ background: {{ color: "#ffffff" }}, textColor: "#526170" }},
            grid: {{ vertLines: {{ color: "#f3f4f6" }}, horzLines: {{ color: "#f3f4f6" }} }},
            timeScale: {{ visible: false, timeVisible: true }}
          }});
          const line = indChart.addLineSeries({{ color: item.color, lineWidth: 2 }});
          line.setData(item.data);
          indChart.timeScale().fitContent();
          const title = document.createElement("div");
          title.className = "pane-label";
          title.textContent = item.panel + " - " + item.name;
          pane.appendChild(title);
          const label = document.createElement("label");
          label.innerHTML = `<input type="checkbox" checked> <span style="color:${{item.color}}">${{item.name}}</span>`;
          label.querySelector("input").addEventListener("change", (event) => pane.style.display = event.target.checked ? "block" : "none");
          indicatorControls.appendChild(label);
        }});

        let currentTool = "pan";
        const shapes = [];
        let selectedIndex = -1;
        let hoverIndex = -1;
        let draft = null;
        let dragState = null;
        overlay.style.pointerEvents = "none";
        function resizeCanvas() {{
          const rect = mainEl.getBoundingClientRect();
          overlay.width = rect.width;
          overlay.height = rect.height;
          overlay.style.width = rect.width + "px";
          overlay.style.height = rect.height + "px";
          draw();
        }}
        function draw() {{
          const ctx = overlay.getContext("2d");
          ctx.clearRect(0, 0, overlay.width, overlay.height);
          shapes.forEach((s, idx) => drawShape(ctx, s, idx === selectedIndex, idx === hoverIndex));
          if (draft) drawShape(ctx, draft, false, true);
        }}
        function drawShape(ctx, s, selected, hovered) {{
          ctx.save();
          ctx.strokeStyle = selected ? "#0f172a" : hovered ? "#0891b2" : "#2563eb";
          ctx.fillStyle = selected ? "rgba(15, 23, 42, 0.10)" : "rgba(37, 99, 235, 0.10)";
          ctx.lineWidth = selected ? 3 : 2;
          if (hovered && !selected) ctx.setLineDash([6, 4]);
          ctx.beginPath();
          if (s.tool === "hline") {{
            ctx.moveTo(0, s.y); ctx.lineTo(overlay.width, s.y); ctx.stroke();
            if (selected) drawHandle(ctx, overlay.width - 12, s.y);
          }} else if (s.tool === "trend") {{
            ctx.moveTo(s.x1, s.y1); ctx.lineTo(s.x2, s.y2); ctx.stroke();
            if (selected) {{ drawHandle(ctx, s.x1, s.y1); drawHandle(ctx, s.x2, s.y2); }}
          }} else if (s.tool === "rect") {{
            const x = Math.min(s.x1, s.x2), y = Math.min(s.y1, s.y2);
            const w = Math.abs(s.x2 - s.x1), h = Math.abs(s.y2 - s.y1);
            ctx.fillRect(x, y, w, h); ctx.strokeRect(x, y, w, h);
            if (selected) {{ drawHandle(ctx, x, y); drawHandle(ctx, x + w, y); drawHandle(ctx, x, y + h); drawHandle(ctx, x + w, y + h); }}
          }}
          ctx.restore();
        }}
        function drawHandle(ctx, x, y) {{
          ctx.save();
          ctx.fillStyle = "#ffffff";
          ctx.strokeStyle = "#0f172a";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(x, y, 5, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          ctx.restore();
        }}
        function getPoint(event) {{
          const rect = overlay.getBoundingClientRect();
          return {{ x: event.clientX - rect.left, y: event.clientY - rect.top }};
        }}
        function distanceToSegment(px, py, x1, y1, x2, y2) {{
          const dx = x2 - x1, dy = y2 - y1;
          if (dx === 0 && dy === 0) return Math.hypot(px - x1, py - y1);
          const t = Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)));
          return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
        }}
        function hitTest(point) {{
          for (let i = shapes.length - 1; i >= 0; i--) {{
            const s = shapes[i];
            if (s.tool === "hline" && Math.abs(point.y - s.y) < 8) return i;
            if (s.tool === "trend" && distanceToSegment(point.x, point.y, s.x1, s.y1, s.x2, s.y2) < 8) return i;
            if (s.tool === "rect") {{
              const x = Math.min(s.x1, s.x2), y = Math.min(s.y1, s.y2);
              const w = Math.abs(s.x2 - s.x1), h = Math.abs(s.y2 - s.y1);
              const nearEdge = point.x >= x - 8 && point.x <= x + w + 8 && point.y >= y - 8 && point.y <= y + h + 8;
              const inside = point.x >= x && point.x <= x + w && point.y >= y && point.y <= y + h;
              if (nearEdge && inside) return i;
            }}
          }}
          return -1;
        }}
        function moveShape(s, dx, dy) {{
          if (s.tool === "hline") s.y += dy;
          else {{ s.x1 += dx; s.y1 += dy; s.x2 += dx; s.y2 += dy; }}
        }}
        function activateTool(tool) {{
          currentTool = tool;
          draft = null;
          dragState = null;
          overlay.style.pointerEvents = currentTool === "pan" ? "none" : "auto";
          overlay.style.cursor = currentTool === "select" ? "default" : currentTool === "pan" ? "default" : "crosshair";
          root.querySelectorAll(".tool-row button").forEach((b) => b.classList.toggle("active", b.dataset.tool === tool));
          draw();
        }}
        root.querySelectorAll(".tool-row button").forEach((btn) => {{
          btn.addEventListener("click", () => {{
            const tool = btn.dataset.tool;
            if (tool === "undo") {{
              shapes.pop();
              selectedIndex = Math.min(selectedIndex, shapes.length - 1);
              draw();
              return;
            }}
            if (tool === "delete") {{
              if (selectedIndex >= 0) {{
                shapes.splice(selectedIndex, 1);
                selectedIndex = -1;
                hoverIndex = -1;
                draw();
              }}
              return;
            }}
            if (tool === "clear") {{
              if (shapes.length && confirm("Delete all drawings on this chart?")) {{
                shapes.length = 0;
                selectedIndex = -1;
                hoverIndex = -1;
                draft = null;
                draw();
              }}
              return;
            }}
            activateTool(tool);
          }});
        }});
        overlay.addEventListener("mousedown", (event) => {{
          if (currentTool === "pan") return;
          const point = getPoint(event);
          if (currentTool === "select") {{
            selectedIndex = hitTest(point);
            if (selectedIndex >= 0) {{
              const s = shapes[selectedIndex];
              dragState = {{ type: "move", start: point, original: {{ ...s }} }};
              overlay.style.cursor = "grabbing";
            }}
            draw();
            return;
          }}
          if (currentTool === "hline") {{
            draft = {{ tool: "hline", y: point.y }};
          }} else {{
            draft = {{ tool: currentTool, x1: point.x, y1: point.y, x2: point.x, y2: point.y }};
          }}
          dragState = {{ type: "draw", start: point }};
          draw();
        }});
        overlay.addEventListener("mousemove", (event) => {{
          if (currentTool === "pan") return;
          const point = getPoint(event);
          if (dragState && dragState.type === "draw" && draft) {{
            if (draft.tool === "hline") draft.y = point.y;
            else {{ draft.x2 = point.x; draft.y2 = point.y; }}
            draw();
            return;
          }}
          if (dragState && dragState.type === "move" && selectedIndex >= 0) {{
            const dx = point.x - dragState.start.x;
            const dy = point.y - dragState.start.y;
            shapes[selectedIndex] = {{ ...dragState.original }};
            moveShape(shapes[selectedIndex], dx, dy);
            draw();
            return;
          }}
          hoverIndex = currentTool === "select" ? hitTest(point) : -1;
          overlay.style.cursor = currentTool === "select" && hoverIndex >= 0 ? "grab" : currentTool === "select" ? "default" : "crosshair";
          draw();
        }});
        window.addEventListener("mouseup", () => {{
          if (dragState && dragState.type === "draw" && draft) {{
            const valid = draft.tool === "hline" || Math.hypot(draft.x2 - draft.x1, draft.y2 - draft.y1) > 8;
            if (valid) {{
              shapes.push(draft);
              selectedIndex = shapes.length - 1;
              activateTool("select");
            }}
          }}
          draft = null;
          dragState = null;
          if (currentTool === "select") overlay.style.cursor = selectedIndex >= 0 ? "grab" : "default";
          draw();
        }});
        window.addEventListener("keydown", (event) => {{
          if ((event.key === "Delete" || event.key === "Backspace") && selectedIndex >= 0) {{
            shapes.splice(selectedIndex, 1);
            selectedIndex = -1;
            hoverIndex = -1;
            draw();
          }}
          if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {{
            shapes.pop();
            selectedIndex = Math.min(selectedIndex, shapes.length - 1);
            draw();
          }}
        }});
        chart.timeScale().fitContent();
        resizeCanvas();
        window.addEventListener("resize", () => {{
          chart.applyOptions({{ width: mainEl.clientWidth }});
          resizeCanvas();
        }});
        </script>
        <style>
        .pq-suite {{ font-family: Inter, system-ui, sans-serif; color: #243d55; }}
        .suite-toolbar {{ display: flex; justify-content: space-between; gap: 16px; align-items: center; margin-bottom: 12px; }}
        .suite-title {{ font-weight: 800; font-size: 16px; }}
        .suite-subtitle {{ color: #5d6e7f; font-size: 12px; margin-top: 2px; }}
        .tool-row {{ display: flex; gap: 6px; flex-wrap: wrap; justify-content: flex-end; }}
        .tool-row button {{ border: 1px solid #d8e0ea; background: #fff; color: #243d55; border-radius: 8px; padding: 7px 10px; cursor: pointer; font-weight: 700; }}
        .tool-row button.active {{ background: #243d55; color: #fff; border-color: #243d55; }}
        .suite-body {{ display: grid; grid-template-columns: minmax(0, 1fr) 220px; gap: 14px; }}
        .suite-chart-wrap {{ position: relative; border: 1px solid #d8e0ea; border-radius: 8px; overflow: hidden; }}
        .main-chart {{ height: 560px; width: 100%; }}
        .draw-layer {{ position: absolute; inset: 0; pointer-events: none; z-index: 3; }}
        .suite-side {{ border: 1px solid #d8e0ea; border-radius: 8px; padding: 10px; background: #f8fbfd; max-height: 560px; overflow: auto; }}
        .side-title {{ font-weight: 800; font-size: 12px; margin: 6px 0; color: #243d55; }}
        .suite-side label {{ display: block; font-size: 12px; margin: 7px 0; }}
        .indicator-panes {{ display: grid; gap: 10px; margin-top: 12px; }}
        .indicator-pane {{ position: relative; height: 150px; border: 1px solid #d8e0ea; border-radius: 8px; overflow: hidden; }}
        .pane-label {{ position: absolute; left: 10px; top: 6px; z-index: 2; font-size: 12px; font-weight: 800; background: rgba(255,255,255,.82); padding: 2px 6px; border-radius: 6px; }}
        @media (max-width: 900px) {{ .suite-body {{ grid-template-columns: 1fr; }} .suite-side {{ max-height: none; }} }}
        </style>
        """,
        height=860,
    )


@st.dialog("Chart Suite", width="large")
def render_backtest_chart_suite_dialog(backtest_state: dict):
    if not backtest_state:
        st.info("No chart data available.")
        return
    strategy = backtest_state["strategy"]
    results_df = backtest_state["results_df"]
    all_data_df = backtest_state["all_data_df"]
    trades_df = backtest_state["trades_df"]
    backtester = load_backtester_module()
    payload = build_backtest_lightweight_payload(all_data_df, trades_df, strategy, results_df, backtester)
    render_lightweight_backtest_suite(
        payload,
        component_key=f"dialog_{str(backtest_state.get('run_id', 'latest')).replace('-', '_')}",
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

    st.subheader("Strategy JSON Editor")
    selected_theme = st.session_state.selected_editor_theme
    theme_config = EDITOR_THEMES[selected_theme]
    st.caption(
        "Edit the JSON directly. Templates load valid starting points, and the editor "
        f"uses JSON syntax highlighting when the Ace component is available. "
        f"Current theme: `{selected_theme}`."
    )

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
    return editor_value


def render_dsl_copilot(current_code: str):
    with st.container(border=True):
        input_widget_key = f"dsl_copilot_input_widget_{st.session_state.dsl_copilot_input_version}"

        st.subheader("DSL Copilot")
        st.caption(
            "Ask the assistant to explain, debug, or rewrite the strategy JSON. "
            "It reads the current editor content and can propose a full replacement."
        )

        header_left, header_right = st.columns([1, 1])
        with header_left:
            st.caption(
                f"Model: `{st.session_state.selected_llm_model}` | "
                f"Reasoning: `{st.session_state.selected_reasoning_effort}`"
            )
        with header_right:
            if st.button("Clear Chat", use_container_width=True, key="dsl_copilot_clear_chat"):
                clear_dsl_copilot_state()
                st.rerun()

        if not st.session_state.dsl_copilot_messages:
            st.info(
                "Try: `Add a trailing take profit at 2 percent and keep the entry logic unchanged.`"
            )

        for idx, message in enumerate(st.session_state.dsl_copilot_messages):
            role = "assistant" if message["role"] == "assistant" else "user"
            avatar = ai_chat_avatar() if role == "assistant" else user_chat_avatar()
            with st.chat_message(role, avatar=avatar):
                st.markdown(message["content"])
                change_summary = str(message.get("change_summary", "")).strip()
                if change_summary:
                    st.caption(change_summary)
                updated_code = str(message.get("updated_code", "")).strip()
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
            placeholder="Ask for a change, a fix, or an explanation of the current DSL code.",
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
                        advanced_features=bool(st.session_state.get("advanced_features_enabled", False)),
                    )
                st.session_state.dsl_copilot_messages.append(
                    {
                        "role": "assistant",
                        "content": assistant_response["reply_markdown"],
                        "change_summary": assistant_response["change_summary"],
                        "updated_code": assistant_response["updated_code"],
                    }
                )
                st.session_state.dsl_copilot_input_version += 1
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


def render_natural_language_chat_workspace():
    chat = _active_nl_chat()

    with st.container(key="nl_chat_model_bar"):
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
            st.toggle(
                "Advanced price-action features",
                key="advanced_features_enabled",
                help=(
                    "Lets the model create causal pivots, fitted structures, zones, gaps, "
                    "motion measurements, and other named feature columns. Standard mode "
                    "keeps the smaller original DSL prompt."
                ),
            )
            st.radio(
                "Variants",
                options=list(STRATEGY_VARIANT_OPTIONS),
                key="selected_strategy_variant_count",
                horizontal=True,
            )
            st.caption("Independent generations; the highest simulated-return variant is shown.")
            memory_count = len(_strategy_memory_items())
            st.caption(f"Memory: {memory_count}/{MAX_STRATEGY_ITERATION_MEMORY}")
            if st.button("Clear Memory", use_container_width=True, key="clear_nl_chat_memory"):
                clear_strategy_iteration_memory()
                st.rerun()

    with st.container(
        key=f"nl_chat_history_{chat['id']}",
        height=900,
        border=False,
    ):
        messages = chat.get("messages", [])
        if not messages:
            with st.chat_message("assistant", avatar=ai_chat_avatar()):
                st.markdown(
                    "Describe a trading idea. I will compile it into strategy JSON, run the backtest, and show the result."
                )

        has_message_backtests = False
        for message in messages:
            role = "assistant" if message.get("role") == "assistant" else "user"
            avatar = ai_chat_avatar() if role == "assistant" else user_chat_avatar()
            with st.chat_message(role, avatar=avatar):
                content = str(message.get("content", "")).strip()
                if content:
                    st.markdown(content)
                strategy_json = message.get("strategy_json")
                message_backtest_state = message.get("backtest_state")
                if isinstance(strategy_json, dict) and not isinstance(message_backtest_state, dict):
                    with st.expander("Strategy DSL", expanded=False):
                        st.code(pretty_json(strategy_json), language="json")
                if isinstance(message_backtest_state, dict):
                    has_message_backtests = True
                    render_backtest_results(message_backtest_state, chat_mode=True)

        chat_backtest_state = chat.get("last_backtest_state")
        if chat_backtest_state is not None and not has_message_backtests:
            render_backtest_results(chat_backtest_state, chat_mode=True)

    prompt = st.chat_input(
        "Describe or refine a trading strategy",
        key=f"nl_chat_input_{chat['id']}",
    )
    if prompt:
        prompt = str(prompt).strip()
        if prompt:
            st.session_state.user_prompt_text = build_nl_chat_prompt(prompt)
            st.session_state.pending_nl_chat_message = prompt
            append_nl_chat_message("user", prompt)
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


def build_signal_diagnostics(all_data_df: pd.DataFrame, trades_df: pd.DataFrame) -> dict:
    if not isinstance(all_data_df, pd.DataFrame) or all_data_df.empty:
        return {
            "rows": 0,
            "entry_signals": 0,
            "pause_signals": 0,
            "exit_signals": 0,
            "entries_blocked_by_pause": 0,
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

    return {
        "rows": int(len(all_data_df)),
        "entry_signals": _count_bool_column("entry_allowed"),
        "pause_signals": _count_bool_column("pause_allowed"),
        "exit_signals": _count_bool_column("exit_allowed"),
        "entries_blocked_by_pause": int((entry_series & pause_series).sum()),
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
    variant_results = backtest_state.get("variant_results", [])
    prompt_robustness = backtest_state.get("prompt_robustness", {})
    best_variant_index = int(backtest_state.get("best_variant_index", 1) or 1)
    run_id = str(backtest_state.get("run_id", "latest"))
    source_mode = "Natural Language" if input_mode == "Natural Language" else "Strategy JSON"
    backtester = load_backtester_module()
    signal_diagnostics = build_signal_diagnostics(all_data_df, trades_df)

    best_library_id = f"{run_id}_{best_variant_index}"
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
        "<div class='pq-section-subtitle'>Simulation summary first, full audit trail below.</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Backtest results can be wrong, may omit real-world costs or market conditions, "
        "and are not investment advice."
    )

    with st.expander("View Strategy DSL", expanded=False):
        st.caption("This JSON is the executable strategy contract used by the backtester.")
        st.code(pretty_json(strategy), language="json")

    metric_shell = st.container(border=True)
    with metric_shell:
        title_col, source_col, deploy_col = st.columns([0.52, 0.2, 0.28])
        with title_col:
            st.subheader(str(strategy.get("strategy_id", "Strategy")))
            st.caption(build_strategy_brief(strategy))
        with source_col:
            st.metric("Source", source_mode)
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
        m1.metric("Simulated Return", f"{float(metrics['total_return_pct']):.2f}%")
        m2.metric("Sharpe", sharpe_text)
        m3.metric("Drawdown", f"{float(metrics['max_drawdown_pct']):.2f}%")

        aux1, aux2, aux3 = st.columns(3)
        aux1.metric("Final Equity", f"{float(metrics['final_equity']):.2f}")
        aux2.metric("Trades", str(int(metrics["total_trades"])))
        aux3.metric("Win Rate", f"{float(metrics['win_rate_pct']):.2f}%")
        if int(metrics["total_trades"]) == 0:
            entry_signal_count = int(signal_diagnostics.get("entry_signals", 0))
            blocked_entry_count = int(signal_diagnostics.get("entries_blocked_by_pause", 0))
            if entry_signal_count <= 0:
                st.warning(
                    "No trades were generated because the compiled entry signal never became true in the available data."
                )
            elif blocked_entry_count >= entry_signal_count:
                st.warning(
                    f"All {entry_signal_count} entry signals were blocked by `pause_if`. "
                    "The strategy logic is contradictory or the pause rule is too broad."
                )
            else:
                st.warning(
                    "Entry signals were generated, but no closed trades were produced. "
                    f"{blocked_entry_count} were blocked by `pause_if`. Check whether remaining "
                    "signals stayed open or were blocked by sizing, margin, or risk rules."
                )
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Rows Tested", str(int(signal_diagnostics.get("rows", 0))))
            d2.metric("Entry Signals", str(entry_signal_count))
            d3.metric("Pause Signals", str(int(signal_diagnostics.get("pause_signals", 0))))
            d4.metric("Exit Signals", str(int(signal_diagnostics.get("exit_signals", 0))))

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
            render_backtest_chart_suite_dialog(backtest_state)

    chart_left, chart_right = st.columns(2, gap="medium")
    with chart_left:
        with st.container(border=True):
            st.caption("EQUITY CURVE")
            st.plotly_chart(
                build_equity_figure(curve_df, compact=True),
                use_container_width=True,
                config={"displayModeBar": False, "scrollZoom": False, "displaylogo": False, "staticPlot": True},
                key=f"backtest_equity_{run_id}",
            )
    with chart_right:
        with st.container(border=True):
            st.caption("TRADE PREVIEW")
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

    st.subheader("Robustness")
    if input_mode == "Natural Language":
        successful_variants = [
            variant for variant in variant_results if not variant.get("error") and variant.get("metrics") is not None
        ]
        winner_variant = next(
            (variant for variant in variant_results if int(variant["variant_index"]) == best_variant_index),
            None,
        )
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Prompt Robustness", f"{float(prompt_robustness.get('score', 0.0)):.0f}/100")
        r2.metric("Return Consistency", f"{float(prompt_robustness.get('return_consistency_pct', 0.0)):.0f}/100")
        r3.metric("Drawdown Consistency", f"{float(prompt_robustness.get('drawdown_consistency_pct', 0.0)):.0f}/100")
        r4.metric("Volatility Consistency", f"{float(prompt_robustness.get('volatility_consistency_pct', 0.0)):.0f}/100")
        st.caption(
            str(prompt_robustness.get("summary", "")).strip()
            or "Higher means independently generated variants behaved more like the selected variant."
        )
        st.caption(
            f"Variants tested: `{len(variant_results)}` | Successful: `{len(successful_variants)}` | "
            "Selected by highest simulated return: "
            f"`{winner_variant['label'] if winner_variant is not None else 'n/a'}`"
        )
        if len(variant_results) == 1:
            st.caption("A single generated strategy cannot prove robustness. Use 3 or 7 variants for a stronger sample.")
    else:
        st.caption("Robustness scores are available in Natural Language mode with multiple generated variants.")

    deploy_col, deploy_note_col = st.columns([0.3, 0.7])
    with deploy_col:
        render_deploy_strategy_button(
            strategy,
            button_key=f"deploy_after_robustness_{run_id}",
            source_label=strategy.get("strategy_id", "Strategy"),
            button_label="Deploy To Live",
            library_id=best_library_id,
        )
    with deploy_note_col:
        st.caption(
            "Deploy sends this strategy to the Live Terminal using the Coinbase product and interval selected in the sidebar."
        )

    if not chat_mode:
        render_result_review_panel(run_id)

    with st.expander("Advanced Results", expanded=False):
        with st.expander("Signal Diagnostics", expanded=True if int(metrics["total_trades"]) == 0 else False):
            st.dataframe(
                pd.DataFrame([signal_diagnostics]),
                use_container_width=True,
                hide_index=True,
            )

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
                st.dataframe(trades_df, use_container_width=True)

        with st.expander("Drawdown Chart", expanded=False):
            st.plotly_chart(
                build_drawdown_figure(curve_df),
                use_container_width=True,
                key=f"backtest_drawdown_{run_id}",
            )

        with st.expander("Comparison Table", expanded=False):
            st.dataframe(results_df, use_container_width=True)

        with st.expander("Equity Curve Data", expanded=False):
            st.dataframe(curve_df, use_container_width=True)

        with st.expander("Strategy Card", expanded=False):
            render_strategy_card(
                best_item,
                prefix=f"backtest_best_{run_id}",
                show_deploy=True,
            )

        if input_mode == "Natural Language":
            st.markdown("**Variant Summary And Details**")
            variant_summary_frame = build_variant_summary_frame(
                variant_results,
                best_variant_index,
                prompt_robustness.get("per_variant_scores", {}),
            )
            st.dataframe(variant_summary_frame, use_container_width=True, hide_index=True)

            for variant in sorted(variant_results, key=lambda item: int(item["variant_index"])):
                is_winner = int(variant["variant_index"]) == best_variant_index
                variant_title = variant["label"] + (" (Highest simulated return)" if is_winner else "")
                variant_strategy = variant.get("strategy") or variant.get("generated_strategy_json")
                confidence_vs_winner = prompt_robustness.get("per_variant_scores", {}).get(
                    int(variant["variant_index"]),
                    np.nan,
                )
                with st.expander(variant_title, expanded=False):
                    if np.isfinite(float(confidence_vs_winner)):
                        st.caption(f"Similarity to selected variant: `{float(confidence_vs_winner):.0f}/100`")
                    if variant.get("error"):
                        st.error(variant["error"])
                    elif variant_strategy is not None:
                        variant_metrics = variant.get("metrics") or {}
                        metric_cols = st.columns(4)
                        metric_cols[0].metric("Return", f"{float(variant_metrics.get('total_return_pct', 0.0)):.2f}%")
                        metric_cols[1].metric("Drawdown", f"{float(variant_metrics.get('max_drawdown_pct', 0.0)):.2f}%")
                        variant_sharpe = float(variant_metrics.get("sharpe", np.nan))
                        metric_cols[2].metric("Sharpe", "n/a" if np.isnan(variant_sharpe) else f"{variant_sharpe:.2f}")
                        metric_cols[3].metric("Trades", str(int(variant_metrics.get("total_trades", 0))))
                        st.code(pretty_json(variant_strategy), language="json")
                    elif variant.get("raw_response_text"):
                        st.code(variant["raw_response_text"], language="json")

        with st.expander("Execution Logs", expanded=False):
            best_variant = next(
                (
                    variant
                    for variant in variant_results
                    if int(variant["variant_index"]) == best_variant_index
                ),
                None,
            )
            logs_text = str((best_variant or {}).get("logs_text", "")).strip()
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
            st.dataframe(signal_frame, use_container_width=True, hide_index=True)
        with summary_right:
            open_trade_frame = pd.DataFrame(final_state.get("open_trades", []))
            if open_trade_frame.empty:
                st.info("No paper trades are currently open.")
            else:
                st.dataframe(open_trade_frame, use_container_width=True)

        book_left, book_right = st.columns(2, gap="large")
        with book_left:
            st.caption("Bids")
            st.dataframe(
                build_order_book_frame(order_book.get("bids", [])),
                use_container_width=True,
                hide_index=True,
            )
        with book_right:
            st.caption("Asks")
            st.dataframe(
                build_order_book_frame(order_book.get("asks", [])),
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("**Closed Trades**")
        if trades_df.empty:
            st.info("No paper trades have closed in the current live window.")
        else:
            st.dataframe(trades_df.tail(30), use_container_width=True)

        if not results_df.empty:
            st.markdown("**Backtest Rule Table**")
            st.dataframe(results_df, use_container_width=True)

        if not all_data_df.empty:
            st.markdown("**Latest Market Data**")
            st.dataframe(all_data_df.tail(50), use_container_width=True)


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
            st.dataframe(history, use_container_width=True, hide_index=True)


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


def _education_role_icon(role: str) -> Path:
    return {
        "ai": AI_ICON_PATH,
        "code": CODE_ICON_PATH,
        "human": USER_ICON_PATH,
    }.get(str(role), USER_ICON_PATH)


def render_education_workspace():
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
        if role_icon.exists():
            st.image(str(role_icon), width=54)
    with title_col:
        st.markdown("<div class='pq-section-title'>PocketQuant Education</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='pq-section-subtitle'>Start in one minute, learn the complete DSL, then use every registered feature deliberately.</div>",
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
            st.subheader("Indicator & feature lookup")
            if reference_matches:
                selected_reference_name = st.selectbox(
                    "Matching functions",
                    [entry["name"] for entry in reference_matches],
                    key="education_reference_match",
                )
                selected_reference = next(
                    entry for entry in reference_matches
                    if entry["name"] == selected_reference_name
                )
                st.caption(selected_reference["kind"].upper())
                st.markdown(f"### `{selected_reference['name']}`")
                st.code(selected_reference["signature"], language=None)
                st.write(selected_reference["description"])
                st.markdown(selected_reference["usage"])
            else:
                st.info("No indicator or feature matches this search.")

    with st.container(border=True):
        st.caption(
            f"{chapter['track'].upper()} · {chapter['section'].upper()} · "
            f"CHAPTER {chapter_index + 1} · {chapter['minutes']} MIN"
        )
        st.header(chapter["title"])
        st.markdown(chapter["lesson"])
        if chapter.get("dsl_example"):
            with st.expander("Copy the deterministic DSL strategy", expanded=False):
                st.code(chapter["dsl_example"], language="json")
        st.info(f"Key idea: {chapter['takeaway']}")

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
            st.rerun()
    with next_col:
        if st.button(
            "Next chapter",
            disabled=chapter_index == len(chapter_ids) - 1,
            use_container_width=True,
        ):
            st.session_state.pending_education_chapter_id = chapter_ids[chapter_index + 1]
            st.rerun()


ensure_editor_state()

pending_education_chapter_id = st.session_state.pop("pending_education_chapter_id", None)
if pending_education_chapter_id:
    pending_education_chapter = next(
        (chapter for chapter in EDUCATION_CHAPTERS if chapter["id"] == pending_education_chapter_id),
        None,
    )
    if pending_education_chapter is not None:
        st.session_state.education_chapter_id = pending_education_chapter_id

pending_workspace_mode = st.session_state.pop("pending_workspace_mode", None)
if pending_workspace_mode in {"DSL Coding", "Natural Language", "Live Terminal", "Education"}:
    st.session_state.workspace_mode = pending_workspace_mode

with st.container(key="workspace_mode_switch_shell"):
    app_mode = st.segmented_control(
        "Workspace",
        options=["DSL Coding", "Natural Language", "Live Terminal", "Education"],
        key="workspace_mode",
        label_visibility="collapsed",
    )
input_mode = "Strategy JSON" if app_mode == "DSL Coding" else app_mode

with st.sidebar:
    if app_mode == "Education":
        st.markdown("## PocketQuant Course")
        st.text_input(
            "Search indicators & features",
            key="education_reference_query",
            placeholder="ATR, pivot, trendline, lookback…",
        )
        education_completed = _education_completed_ids()
        education_total = len(EDUCATION_CHAPTERS)
        education_progress = len(education_completed) / education_total
        st.progress(
            education_progress,
            text=f"{len(education_completed)} of {education_total} chapters",
        )
        st.caption("Choose a fast start or open a grouped section.")

        quick_nl, quick_dsl = st.columns(2)
        with quick_nl:
            if st.button("AI · 1 min", key="education_quick_nl", use_container_width=True):
                st.session_state.pending_education_chapter_id = "ai_one_minute"
                st.rerun()
        with quick_dsl:
            if st.button("DSL · 20 min", key="education_quick_dsl", use_container_width=True):
                st.session_state.pending_education_chapter_id = "dsl_twenty_minutes"
                st.rerun()

        legend_columns = st.columns(3)
        for legend_column, role, label in zip(
            legend_columns,
            ("ai", "code", "human"),
            ("AI help", "DSL", "Human"),
        ):
            with legend_column:
                icon_path = _education_role_icon(role)
                if icon_path.exists():
                    st.image(str(icon_path), width=28)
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
                        if icon_path.exists():
                            st.image(str(icon_path), width=24)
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
    else:
        st.header("Configuration")

    if app_mode == "DSL Coding":
        template_name = st.selectbox(
            "Template",
            options=list(STRATEGY_TEMPLATES.keys()),
            key="selected_template",
        )
        st.caption(TEMPLATE_DESCRIPTIONS[template_name])
        editor_theme = st.selectbox(
            "Editor Theme",
            options=list(EDITOR_THEMES.keys()),
            key="selected_editor_theme",
        )
        st.caption(EDITOR_THEMES[editor_theme]["description"])
        selected_model = st.selectbox(
            "AI Model",
            options=list(LLM_MODEL_OPTIONS.keys()),
            key="selected_llm_model",
        )
        st.caption(LLM_MODEL_OPTIONS[selected_model])
        selected_reasoning_effort = st.selectbox(
            "Reasoning Effort",
            options=list(REASONING_EFFORT_OPTIONS.keys()),
            key="selected_reasoning_effort",
        )
        st.caption(REASONING_EFFORT_OPTIONS[selected_reasoning_effort])
        st.toggle(
            "Advanced price-action features",
            key="advanced_features_enabled",
            help="Enables the optional named feature-function DSL for the copilot.",
        )
        if st.button("Load Template", use_container_width=True):
            load_template_into_state(template_name)
        user_prompt = DEFAULT_PROMPT
        strategy_json_text = st.session_state.strategy_json_text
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
    elif app_mode == "Live Terminal":
        user_prompt = st.session_state.user_prompt_text
        strategy_json_text = ""
        st.caption("Live Terminal is crypto-only for now and uses Coinbase public market data.")
    else:
        user_prompt = st.session_state.user_prompt_text
        strategy_json_text = ""

    if app_mode != "Education":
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

    run_button = (
        st.button("Run Backtest", type="primary", use_container_width=True)
        if app_mode in {"DSL Coding", "Natural Language"}
        else False
    )


retry_button = False
if app_mode == "DSL Coding":
    render_strategy_tutorial()
    editor_col, copilot_col = st.columns([1.75, 1.1], gap="large")
    with editor_col:
        strategy_json_text = render_strategy_editor()
    with copilot_col:
        render_dsl_copilot(st.session_state.strategy_json_text)
elif app_mode == "Natural Language":
    render_natural_language_chat_workspace()
elif app_mode == "Education":
    render_education_workspace()


action = None
if run_button:
    action = "run"
elif st.session_state.get("pending_result_review_retry"):
    action = "retry"
elif st.session_state.get("pending_nl_chat_message"):
    action = "run"
elif retry_button:
    action = "retry"


if action is not None:
    status = st.status("Generating backtest...", expanded=False)
    generated_variants: list[dict] = []
    variant_results: list[dict] = []
    effective_input_mode = input_mode if action == "run" else "Natural Language"

    try:
        pending_chat_message = str(st.session_state.get("pending_nl_chat_message", "")).strip()
        was_result_review_retry = bool(st.session_state.get("pending_result_review_retry"))
        st.session_state.pending_result_review_retry = False
        st.session_state.pending_nl_chat_message = ""
        status.write("Loading backtester module.")
        backtester = load_backtester_module()

        if effective_input_mode == "Strategy JSON":
            status.write("Parsing strategy JSON.")
            strategy_payload = json.loads(strategy_json_text)
            generated_variants = [
                {
                    "variant_index": 1,
                    "label": "Strategy 1",
                    "strategy_payload": strategy_payload,
                    "generated_strategy_json": strategy_payload,
                    "raw_response_text": serialize_payload_for_display(strategy_payload),
                    "error": None,
                }
            ]
        else:
            selected_model = st.session_state.selected_llm_model
            selected_reasoning_effort = st.session_state.selected_reasoning_effort
            selected_variant_count = int(st.session_state.selected_strategy_variant_count)
            advanced_features_enabled = bool(st.session_state.get("advanced_features_enabled", False))
            if action == "retry":
                status.write(
                    "Regenerating strategy variants from feedback with OpenAI "
                    f"using {selected_model} ({selected_reasoning_effort})."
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
                    "Generating strategy variants from natural language with OpenAI "
                    f"using {selected_model} ({selected_reasoning_effort})."
                )
                prompt_to_send = user_prompt
            status.write(
                f"Requesting {selected_variant_count} strategy variant(s) from the model."
            )
            generated_variants = request_strategy_variants(
                backtester,
                prompt_to_send,
                selected_variant_count,
                selected_model,
                selected_reasoning_effort,
                advanced_features_enabled,
            )
            generated_count = sum(1 for variant in generated_variants if not variant.get("error"))
            if action == "retry":
                status.write(
                    f"Strategy regeneration completed for {generated_count} "
                    f"of {selected_variant_count} variant(s)."
                )
            else:
                status.write(
                    f"Strategy generation completed for {generated_count} "
                    f"of {selected_variant_count} variant(s)."
                )

        variant_results = [variant.copy() for variant in generated_variants if variant.get("error")]
        generated_successes = [variant for variant in generated_variants if not variant.get("error")]
        if not generated_successes:
            raise RuntimeError("All strategy generations failed.")

        total_generated_successes = len(generated_successes)
        for offset, variant in enumerate(generated_successes, start=1):
            status.write(
                f"Backtesting {variant['label']} "
                f"({offset}/{total_generated_successes})."
            )
            try:
                variant_results.append(
                    {
                        **variant,
                        **run_strategy_variant_backtest(backtester, variant["strategy_payload"]),
                    }
                )
            except Exception as exc:
                variant_results.append(
                    {
                        **variant,
                        "error": str(exc),
                        "strategy": None,
                        "results_df": None,
                        "all_data_df": None,
                        "trades_df": None,
                        "curve_df": None,
                        "metrics": None,
                        "logs_text": "",
                    }
                )

        successful_variants = [
            variant
            for variant in variant_results
            if not variant.get("error") and variant.get("metrics") is not None
        ]
        if not successful_variants:
            raise RuntimeError("All tested strategies failed during backtest.")

        status.update(label="Backtest completed.", state="complete")

        ranked_variants = rank_strategy_variants(successful_variants)
        best_variant = ranked_variants[0]
        prompt_robustness = compute_prompt_robustness_score(
            variant_results,
            best_variant["variant_index"],
        )
        remember_strategy_iteration(
            action=action,
            base_prompt=st.session_state.user_prompt_text if effective_input_mode == "Natural Language" else "Strategy JSON",
            improvement_request=st.session_state.retry_feedback_text if action == "retry" else "",
            strategy_payload=best_variant["strategy"],
            metrics=best_variant["metrics"],
        )
        persist_backtest_state(
            run_id=int(time.time() * 1000),
            input_mode=effective_input_mode,
            best_variant_index=best_variant["variant_index"],
            prompt_robustness=prompt_robustness,
            strategy=best_variant["strategy"],
            results_df=best_variant["results_df"],
            all_data_df=best_variant["all_data_df"],
            trades_df=best_variant["trades_df"],
            curve_df=best_variant["curve_df"],
            metrics=best_variant["metrics"],
            variant_results=variant_results,
        )
        if effective_input_mode == "Natural Language":
            best_metrics = best_variant["metrics"]
            assistant_text = (
                f"Backtest complete. Return {float(best_metrics['total_return_pct']):.2f}%, "
                f"drawdown {float(best_metrics['max_drawdown_pct']):.2f}%, "
                f"trades {int(best_metrics['total_trades'])}."
            )
            backtest_state_copy = copy.deepcopy(st.session_state.last_backtest_state)
            append_nl_chat_message(
                "assistant",
                assistant_text,
                strategy_payload=best_variant["strategy"],
                backtest_state=backtest_state_copy,
            )
            _active_nl_chat()["last_backtest_state"] = backtest_state_copy
        sync_strategy_library_from_backtest_state(st.session_state.last_backtest_state)
        if effective_input_mode == "Natural Language":
            st.rerun()

    except json.JSONDecodeError as exc:
        status.update(label="Backtest failed.", state="error")
        failure_message = build_strategy_failure_message([f"Invalid strategy JSON: {exc}"])
        if effective_input_mode == "Natural Language":
            append_nl_chat_message("assistant", failure_message)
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
            append_nl_chat_message("assistant", failure_message)
            st.rerun()
        st.error(failure_message)
    except Exception as exc:
        status.update(label="Backtest failed.", state="error")
        failure_errors = [
            variant.get("error")
            for variant in variant_results
            if variant.get("error")
        ]
        if not failure_errors:
            failure_errors = [
                variant.get("error")
                for variant in generated_variants
                if variant.get("error")
            ]
        if not failure_errors:
            failure_errors = [str(exc)]
        failure_message = build_strategy_failure_message(failure_errors)

        if effective_input_mode == "Natural Language":
            invalid_strategy = next(
                (
                    variant.get("generated_strategy_json")
                    for variant in generated_variants
                    if isinstance(variant.get("generated_strategy_json"), dict)
                ),
                None,
            )
            append_nl_chat_message(
                "assistant",
                failure_message,
                strategy_payload=invalid_strategy,
            )
            st.rerun()

        st.error(failure_message)
        if generated_variants:
            with st.expander("Generated Strategy Variants", expanded=True):
                for variant in sorted(generated_variants, key=lambda item: int(item["variant_index"])):
                    with st.expander(variant["label"], expanded=bool(variant.get("error"))):
                        if variant.get("error"):
                            st.error(variant["error"])
                        variant_strategy = variant.get("generated_strategy_json")
                        if variant_strategy is not None:
                            st.json(variant_strategy)
                        elif variant.get("raw_response_text"):
                            st.code(variant["raw_response_text"], language="json")

if st.session_state.get("last_backtest_state") is not None:
    sync_strategy_library_from_backtest_state(st.session_state.last_backtest_state)

if app_mode == "DSL Coding" and st.session_state.get("last_backtest_state") is not None:
    render_backtest_results(st.session_state.last_backtest_state)

if app_mode == "Live Terminal":
    render_live_deployment_queue()
    render_integrated_live_terminal()

st.caption(f"Frontend file: {Path(__file__).name}")
