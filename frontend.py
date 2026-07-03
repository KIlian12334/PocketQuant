import contextlib
import copy
import importlib
import io
import json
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
from streamlit_sortables import sort_items

import coinbase_live
import coinbase_ws_engine
import dsl_editor_assistant


DEFAULT_PROMPT = (
    "go long once when rsi goes to normal coming from underbought "
    "use stop loss at 4 percent and a trailing take profit activating at 2 percent"
)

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
SUPPORTED_LIVE_INTERVALS = tuple(coinbase_live.COINBASE_INTERVAL_TO_PANDAS_FREQ.keys())
DEFAULT_PORTFOLIO_NAMES = ("Core", "Momentum", "Mean Reversion")


st.set_page_config(page_title="PocketQuant Backtester", layout="wide")
st.title("PocketQuant Backtesting Terminal")
st.markdown(
    "Run the real backtester directly from Streamlit. "
    "Use `Strategy JSON` if you want to skip the API key entirely."
)
st.info(
    "Research and low-latency Coinbase live deployment now run in this same workspace."
)
st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(217, 230, 255, 0.55), transparent 32%),
            radial-gradient(circle at top right, rgba(255, 232, 214, 0.45), transparent 28%),
            linear-gradient(180deg, #f4f0e8 0%, #eef3f7 48%, #f8fbfd 100%);
    }
    .pq-shell {
        border: 1px solid rgba(36, 61, 85, 0.12);
        border-radius: 22px;
        padding: 1rem 1.1rem;
        background: rgba(255, 255, 255, 0.78);
        backdrop-filter: blur(6px);
        box-shadow: 0 14px 35px rgba(34, 48, 64, 0.08);
        margin-bottom: 1rem;
    }
    .pq-section-title {
        font-size: 1.25rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        color: #243d55;
        margin-bottom: 0.2rem;
    }
    .pq-section-subtitle {
        color: #5d6e7f;
        margin-bottom: 0.5rem;
    }
    .pq-card {
        border: 1px solid rgba(36, 61, 85, 0.12);
        border-radius: 18px;
        background: rgba(255, 255, 255, 0.92);
        padding: 0.85rem 0.95rem;
        box-shadow: 0 8px 22px rgba(34, 48, 64, 0.05);
        margin-bottom: 0.65rem;
    }
    .pq-card-title {
        font-size: 1rem;
        font-weight: 700;
        color: #223040;
        margin-bottom: 0.15rem;
    }
    .pq-card-copy {
        color: #526170;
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
        background: #edf3f8;
        color: #29445b;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .pq-lab-grid {
        display: grid;
        gap: 0.8rem;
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


def build_retry_prompt(base_prompt: str, feedback: str) -> str:
    feedback_text = feedback.strip()
    if not feedback_text:
        raise ValueError("Enter a retry message before regenerating the strategy.")

    base_prompt_text = base_prompt.strip()
    if not base_prompt_text:
        return f"The user was not happy with the strategy because: {feedback_text}"

    return (
        f"Original user request:\n{base_prompt_text}\n\n"
        f"The user was not happy with the strategy because: {feedback_text}\n"
        "Return a corrected full strategy JSON."
    )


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
) -> list[dict]:
    normalized_variant_count = int(variant_count)
    if normalized_variant_count < 1:
        raise ValueError("Strategy variant count must be at least 1.")

    def request_one(index: int) -> dict:
        strategy_payload = backtester.request_strategy_from_llm(
            prompt_to_send,
            backtester.system_prompt,
            model_name=model_name,
            reasoning_effort=reasoning_effort,
        )
        generated_strategy_json = backtester.parse_strategy_payload(strategy_payload)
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


def schedule_live_deployment(
    strategy_payload: dict,
    source_label: str,
    *,
    library_id: str | None = None,
    portfolio_name: str = "",
):
    deploy_at = time.time() + 5.0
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
                    f"<span class='pq-chip'>Sharpe {'n/a' if np.isnan(float(metrics['sharpe'])) else f'{float(metrics['sharpe']):.2f}'}</span>"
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
            "summary": "Single-variant runs do not provide a robustness sample, so the confidence stays at 0.",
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
        raise ValueError("Winner variant metrics are missing.")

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
            "0 means the winner looks isolated versus the rest of the sample. "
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
                "Status": "Winner" if is_winner else ("Failed" if variant.get("error") else "OK"),
                "Strategy ID": strategy_id,
                "Total Return %": metrics.get("total_return_pct", np.nan),
                "Max Drawdown %": metrics.get("max_drawdown_pct", np.nan),
                "Equity Volatility %": metrics.get("equity_volatility_pct", np.nan),
                "Sharpe": metrics.get("sharpe", np.nan),
                "Win Rate %": metrics.get("win_rate_pct", np.nan),
                "Trades": metrics.get("total_trades", np.nan),
                "Confidence vs Winner": score_lookup.get(int(variant["variant_index"]), np.nan),
                "Error": variant.get("error", ""),
            }
        )

    return pd.DataFrame(rows)


def build_equity_figure(curve_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=curve_df.index,
            y=curve_df["equity"],
            mode="lines",
            name="Equity",
            line={"width": 2},
        )
    )
    fig.update_layout(
        title="Portfolio Equity",
        xaxis_title="Time",
        yaxis_title="Equity",
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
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


def _resolve_primary_price_column(all_data_df: pd.DataFrame, backtester) -> str | None:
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
) -> go.Figure:
    price_col = _resolve_primary_price_column(all_data_df, backtester)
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

    has_volume = bool(volume_col and volume_col in all_data_df.columns)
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
        height=760 + (220 * len(ordered_panel_keys)),
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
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

    fig.update_layout(dragmode="pan")

    return fig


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
                - `(15m_GC=F_close)_all.max`
                - `(15m_GC=F_close)_all.max%-5`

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
            with st.chat_message(role):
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
            '`The user was not happy with the strategy because: ...`'
        )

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


def render_backtest_results(backtest_state: dict):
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

    st.markdown("<div class='pq-section-title'>Backtesting Lab</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='pq-section-subtitle'>Generate, compare, and promote strategies without losing the latest successful run.</div>",
        unsafe_allow_html=True,
    )

    header_col, meta_col = st.columns([0.72, 0.28])
    with header_col:
        st.subheader("Latest Result")
        if input_mode == "Natural Language" and len(variant_results) > 1:
            st.caption(
                "Winner selected by total return, with lower drawdown and lower volatility used as tie-breakers."
            )
        else:
            st.caption("The latest successful backtest stays pinned here for deployment and portfolio building.")
    with meta_col:
        st.metric("Source", source_mode)

    best_library_id = f"{run_id}_{best_variant_index}"
    best_item = resolve_strategy_item(
        library_id=best_library_id,
        source_label=strategy.get("strategy_id", "Strategy"),
        strategy_payload=strategy,
        metrics=metrics,
        curve_df=curve_df,
        trades_df=trades_df,
    )

    strategy_col, metrics_col = st.columns([1.05, 0.95], gap="large")
    with strategy_col:
        render_strategy_card(
            best_item,
            prefix=f"backtest_best_{run_id}",
            show_deploy=True,
        )

    with metrics_col:
        st.subheader("Metrics")
        if input_mode == "Natural Language":
            st.metric("Prompt Robustness", f"{float(prompt_robustness.get('score', 0.0)):.0f}/100")
            st.caption(
                str(prompt_robustness.get("summary", "")).strip()
                or "Higher means the other prompt variants behaved more like the winner."
            )
            r1, r2, r3 = st.columns(3)
            successful_variants = [
                variant for variant in variant_results if not variant.get("error") and variant.get("metrics") is not None
            ]
            r1.metric("Variants Tested", str(len(variant_results)))
            r2.metric("Successful Backtests", str(len(successful_variants)))
            winner_variant = next(
                (variant for variant in variant_results if int(variant["variant_index"]) == best_variant_index),
                None,
            )
            r3.metric("Winner", winner_variant["label"] if winner_variant is not None else "n/a")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Final Equity", f"{float(metrics['final_equity']):.2f}")
        m2.metric("Total Return", f"{float(metrics['total_return_pct']):.2f}%")
        m3.metric("Win Rate", f"{float(metrics['win_rate_pct']):.2f}%")
        m4.metric("Total Trades", str(int(metrics["total_trades"])))

        m5, m6, m7 = st.columns(3)
        m5.metric("Max Drawdown", f"{float(metrics['max_drawdown_pct']):.2f}%")
        m6.metric("Volatility", f"{float(metrics['equity_volatility_pct']):.2f}%")
        sharpe_text = "n/a" if np.isnan(float(metrics["sharpe"])) else f"{float(metrics['sharpe']):.2f}"
        m7.metric("Sharpe", sharpe_text)

    chart_left, chart_right = st.columns(2, gap="large")

    with chart_left:
        st.plotly_chart(build_equity_figure(curve_df), use_container_width=True)

    with chart_right:
        st.plotly_chart(build_drawdown_figure(curve_df), use_container_width=True)

    with st.expander("Show Market View", expanded=False):
        st.caption(
            "Drag and zoom through the full period with OHLCV candles, trade markers, and strategy indicators."
        )
        st.plotly_chart(
            build_backtest_market_figure(all_data_df, trades_df, strategy, results_df, backtester),
            use_container_width=True,
            config={"scrollZoom": True, "displaylogo": False},
        )

    with st.expander("Show Trades", expanded=False):
        if trades_df.empty:
            st.info("No closed trades were generated.")
        else:
            st.dataframe(trades_df, use_container_width=True)

    with st.expander("Show Comparison Table", expanded=False):
        st.dataframe(results_df, use_container_width=True)

    with st.expander("Show Equity Curve Data", expanded=False):
        st.dataframe(curve_df, use_container_width=True)

    if input_mode == "Natural Language":
        with st.expander("Prompt Robustness Details", expanded=False):
            c1, c2, c3 = st.columns(3)
            c1.metric(
                "Return Consistency",
                f"{float(prompt_robustness.get('return_consistency_pct', 0.0)):.0f}/100",
            )
            c2.metric(
                "Drawdown Consistency",
                f"{float(prompt_robustness.get('drawdown_consistency_pct', 0.0)):.0f}/100",
            )
            c3.metric(
                "Volatility Consistency",
                f"{float(prompt_robustness.get('volatility_consistency_pct', 0.0)):.0f}/100",
            )
            if len(variant_results) == 1:
                st.caption(
                    "A single generated strategy cannot prove robustness. Use 3 or 7 variants to compare prompt stability."
                )

    if input_mode == "Natural Language":
        with st.expander("Variant Summary", expanded=False):
            variant_summary_frame = build_variant_summary_frame(
                variant_results,
                best_variant_index,
                prompt_robustness.get("per_variant_scores", {}),
            )
            st.dataframe(variant_summary_frame, use_container_width=True, hide_index=True)

        st.markdown("<div class='pq-section-subtitle'>Generated Strategy Variants</div>", unsafe_allow_html=True)
        st.caption(
            "Each variant comes from an independent call with the same prompt. Large dispersion is a warning sign for overfitting."
        )
        for variant in sorted(variant_results, key=lambda item: int(item["variant_index"])):
            is_winner = int(variant["variant_index"]) == best_variant_index
            variant_title = variant["label"] + (" (Winner)" if is_winner else "")
            variant_strategy = variant.get("strategy") or variant.get("generated_strategy_json")
            confidence_vs_winner = prompt_robustness.get("per_variant_scores", {}).get(
                int(variant["variant_index"]),
                np.nan,
            )
            with st.expander(variant_title, expanded=is_winner):
                if variant_strategy is not None and not variant.get("error"):
                    variant_metrics = variant.get("metrics") or {}
                    interval, asset = _extract_strategy_market(variant_strategy)
                    brief = build_strategy_brief(variant_strategy)
                    chip_html = (
                        f"<div class='pq-chip-row'>"
                        f"<span class='pq-chip'>{asset}</span>"
                        f"<span class='pq-chip'>{interval}</span>"
                        f"<span class='pq-chip'>Return {float(variant_metrics.get('total_return_pct', 0.0)):.1f}%</span>"
                        f"<span class='pq-chip'>DD {float(variant_metrics.get('max_drawdown_pct', 0.0)):.1f}%</span>"
                        f"<span class='pq-chip'>Trades {int(variant_metrics.get('total_trades', 0))}</span>"
                        f"</div>"
                    )
                    st.markdown(
                        (
                            "<div class='pq-card'>"
                            f"<div class='pq-card-title'>{variant_strategy.get('strategy_id', variant['label'])}</div>"
                            f"<div class='pq-card-copy'>{brief}</div>"
                            f"{chip_html}"
                            "</div>"
                        ),
                        unsafe_allow_html=True,
                    )
                action_col, meta_col = st.columns([0.34, 0.66])
                with action_col:
                    if variant_strategy is not None and not variant.get("error"):
                        render_deploy_strategy_button(
                            variant_strategy,
                            button_key=f"deploy_variant_{run_id}_{variant['variant_index']}",
                            source_label=f"{variant['label']} / {variant_strategy.get('strategy_id', 'strategy')}",
                            button_label="Deploy This Variant",
                            library_id=f"{run_id}_{int(variant['variant_index'])}",
                        )
                with meta_col:
                    if np.isfinite(float(confidence_vs_winner)):
                        st.caption(f"Similarity to winner: `{float(confidence_vs_winner):.0f}/100`")
                if variant.get("error"):
                    st.error(variant["error"])
                elif variant_strategy is not None:
                    metric_cols = st.columns(4)
                    variant_metrics = variant.get("metrics") or {}
                    metric_cols[0].metric("Return", f"{float(variant_metrics.get('total_return_pct', 0.0)):.2f}%")
                    metric_cols[1].metric("Drawdown", f"{float(variant_metrics.get('max_drawdown_pct', 0.0)):.2f}%")
                    variant_sharpe = float(variant_metrics.get("sharpe", np.nan))
                    metric_cols[2].metric("Sharpe", "n/a" if np.isnan(variant_sharpe) else f"{variant_sharpe:.2f}")
                    metric_cols[3].metric("Trades", str(int(variant_metrics.get("total_trades", 0))))
                    st.json(variant_strategy)
                    variant_trades = variant.get("trades_df")
                    if isinstance(variant_trades, pd.DataFrame) and not variant_trades.empty:
                        st.dataframe(variant_trades.tail(20), use_container_width=True)
                elif variant.get("raw_response_text"):
                    st.code(variant["raw_response_text"], language="json")

                logs_text = str(variant.get("logs_text", "")).strip()
                if logs_text:
                    st.caption("Execution Logs")
                    st.code(logs_text)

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

    meta_col, action_col = st.columns([0.72, 0.28])
    with meta_col:
        st.caption(
            f"Deployed `{deployed_timestamp}` | Engine `{connection_text}` | "
            f"Portfolio `{meta.get('portfolio_name') or 'Unassigned'}`"
        )
    with action_col:
        if st.button("Stop", key=f"stop_live_deployment_{deployment_id}", use_container_width=True):
            get_live_manager().stop(deployment_id)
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
                )
            with chart_right:
                if curve_df.empty:
                    st.info("No live equity curve yet.")
                else:
                    st.plotly_chart(build_equity_figure(curve_df), use_container_width=True)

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
        st.caption("Queued strategies are handed to the Coinbase WebSocket engine automatically after 5 seconds.")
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


def render_integrated_live_terminal():
    refresh_period = f"{int(st.session_state.live_refresh_seconds)}s" if st.session_state.live_auto_refresh else None

    @st.fragment(run_every=refresh_period)
    def _render():
        manager = get_live_manager()
        deployments = manager.snapshot_all()
        active_count = len(deployments)
        queued_count = len(st.session_state.get("pending_live_deployments", []))
        portfolio_count = len(st.session_state.get("portfolios", []))

        st.markdown("<div class='pq-section-title'>Live Terminal</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='pq-section-subtitle'>Run multiple Coinbase paper deployments side by side, then organize backtested strategies into execution portfolios.</div>",
            unsafe_allow_html=True,
        )

        stats_col_1, stats_col_2, stats_col_3 = st.columns(3)
        stats_col_1.metric("Active Deployments", str(active_count))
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
            columns = st.columns(2, gap="large")
            for index, deployment in enumerate(deployments):
                with columns[index % 2]:
                    render_live_strategy_widget(deployment)

        render_portfolio_workbench()

    _render()


ensure_editor_state()

with st.sidebar:
    st.header("Configuration")
    input_mode = st.radio(
        "Strategy Input",
        options=["Strategy JSON", "Natural Language"],
        index=0,
    )

    if input_mode == "Strategy JSON":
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
        if st.button("Load Template", use_container_width=True):
            load_template_into_state(template_name)
        user_prompt = DEFAULT_PROMPT
        strategy_json_text = st.session_state.strategy_json_text
    else:
        strategy_json_text = ""
        prompt_theme = st.selectbox(
            "Prompt Theme",
            options=list(EDITOR_THEMES.keys()),
            key="selected_prompt_theme",
        )
        st.caption(EDITOR_THEMES[prompt_theme]["description"])
        selected_model = st.selectbox(
            "Model",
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
        strategy_variant_count = st.radio(
            "Strategy Variants",
            options=list(STRATEGY_VARIANT_OPTIONS),
            key="selected_strategy_variant_count",
            horizontal=True,
        )
        st.caption(
            "Send the same prompt independently "
            f"{strategy_variant_count} time(s) and keep the most profitable result."
        )
        user_prompt = st.session_state.user_prompt_text
        st.caption("Natural language mode requires a working OpenAI API key.")
        st.caption(
            "It can take 1-2 minutes per generated strategy to create and run the full sample."
        )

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

    run_button = st.button("Run Backtest", type="primary", use_container_width=True)


lab_tab, live_tab = st.tabs(["Backtesting Lab", "Live Terminal"])

retry_button = False
with lab_tab:
    if input_mode == "Strategy JSON":
        render_strategy_tutorial()
        editor_col, copilot_col = st.columns([1.75, 1.1], gap="large")
        with editor_col:
            strategy_json_text = render_strategy_editor()
        with copilot_col:
            render_dsl_copilot(st.session_state.strategy_json_text)
    else:
        user_prompt = render_prompt_editor()
        retry_button = render_retry_panel()
        render_natural_language_tutorial()


action = None
if run_button:
    action = "run"
elif retry_button:
    action = "retry"


if action is not None:
    status = st.status("Preparing backtest...", expanded=True)
    generated_variants: list[dict] = []
    variant_results: list[dict] = []

    try:
        status.write("Loading backtester module.")
        backtester = load_backtester_module()

        if input_mode == "Strategy JSON":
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
            if action == "retry":
                status.write(
                    "Regenerating strategy variants from feedback with OpenAI "
                    f"using {selected_model} ({selected_reasoning_effort})."
                )
                prompt_to_send = build_retry_prompt(
                    st.session_state.user_prompt_text,
                    st.session_state.retry_feedback_text,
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
        persist_backtest_state(
            run_id=int(time.time() * 1000),
            input_mode=input_mode,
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
        sync_strategy_library_from_backtest_state(st.session_state.last_backtest_state)

    except json.JSONDecodeError as exc:
        status.update(label="Backtest failed.", state="error")
        st.error(f"Invalid strategy JSON: {exc}")
    except ModuleNotFoundError as exc:
        status.update(label="Backtest failed.", state="error")
        missing_name = getattr(exc, "name", None) or str(exc)
        if missing_name == "yfinance":
            st.error("Missing dependency: `yfinance`. Install it with `python -m pip install yfinance`.")
        else:
            st.error(f"Missing dependency: {missing_name}")
    except Exception as exc:
        status.update(label="Backtest failed.", state="error")
        st.error(str(exc))
        if input_mode == "Natural Language" and generated_variants:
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

with lab_tab:
    if st.session_state.get("last_backtest_state") is not None:
        render_backtest_results(st.session_state.last_backtest_state)

with live_tab:
    render_live_deployment_queue()
    render_integrated_live_terminal()

st.caption(f"Frontend file: {Path(__file__).name}")
