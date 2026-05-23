import contextlib
import importlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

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


st.set_page_config(page_title="PocketQuant Backtester", layout="wide")
st.title("PocketQuant Backtesting Terminal")
st.markdown(
    "Run the real backtester directly from Streamlit. "
    "Use `Strategy JSON` if you want to skip the API key entirely."
)


def pretty_json(value: dict) -> str:
    return json.dumps(value, indent=2)


def load_backtester_module():
    import backtester_v5

    return importlib.reload(backtester_v5)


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


def compute_metrics(trades_df: pd.DataFrame, curve_df: pd.DataFrame, start_equity: float) -> dict:
    equity = curve_df["equity"].dropna()
    final_equity = float(equity.iloc[-1]) if not equity.empty else float(start_equity)
    total_return_pct = ((final_equity / float(start_equity)) - 1.0) * 100.0 if start_equity else 0.0

    pnl_series = trades_df["pnl_net_approx"] if "pnl_net_approx" in trades_df.columns else pd.Series(dtype=float)
    win_rate = float((pnl_series > 0).mean() * 100.0) if len(pnl_series) else 0.0

    if equity.empty:
        max_drawdown_pct = 0.0
        sharpe = np.nan
    else:
        running_peak = equity.cummax()
        drawdown = ((equity / running_peak) - 1.0) * 100.0
        max_drawdown_pct = float(drawdown.min())

        returns = equity.pct_change().dropna()
        if len(returns) > 1 and float(returns.std(ddof=0)) > 0:
            sharpe = float(np.sqrt(252.0) * returns.mean() / returns.std(ddof=0))
        else:
            sharpe = np.nan

    return {
        "final_equity": final_equity,
        "total_return_pct": total_return_pct,
        "win_rate_pct": win_rate,
        "max_drawdown_pct": max_drawdown_pct,
        "sharpe": sharpe,
        "total_trades": int(len(trades_df)),
    }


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
        user_prompt = st.session_state.user_prompt_text
        st.caption("Natural language mode requires a working OpenAI API key.")
        st.caption("It can take 1-2 minutes to generate and run a strategy.")

    run_button = st.button("Run Backtest", type="primary", use_container_width=True)


retry_button = False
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
    logs_buffer = io.StringIO()
    status = st.status("Preparing backtest...", expanded=True)
    strategy_payload = None
    generated_strategy_json = None

    try:
        status.write("Loading backtester module.")
        backtester = load_backtester_module()

        if input_mode == "Strategy JSON":
            status.write("Parsing strategy JSON.")
            strategy_payload = json.loads(strategy_json_text)
        else:
            selected_model = st.session_state.selected_llm_model
            selected_reasoning_effort = st.session_state.selected_reasoning_effort
            if action == "retry":
                status.write(
                    "Regenerating strategy from feedback with OpenAI "
                    f"using {selected_model} ({selected_reasoning_effort})."
                )
                prompt_to_send = build_retry_prompt(
                    st.session_state.user_prompt_text,
                    st.session_state.retry_feedback_text,
                )
            else:
                status.write(
                    "Generating strategy from natural language with OpenAI "
                    f"using {selected_model} ({selected_reasoning_effort})."
                )
                prompt_to_send = user_prompt
            strategy_payload = backtester.request_strategy_from_llm(
                prompt_to_send,
                backtester.system_prompt,
                model_name=selected_model,
                reasoning_effort=selected_reasoning_effort,
            )
            generated_strategy_json = backtester.parse_strategy_payload(strategy_payload)
            if action == "retry":
                status.write("Strategy regeneration completed.")
            else:
                status.write("Strategy generation completed.")

        status.write("Fetching market data and building indicators.")
        with contextlib.redirect_stdout(logs_buffer):
            strategy, results_df, all_data_df = backtester.build_backtest_inputs(strategy_payload)

        status.write("Running portfolio simulation.")
        with contextlib.redirect_stdout(logs_buffer):
            trades_df, curve_df = backtester.run_backtest(all_data_df, strategy_payload=strategy)

        status.update(label="Backtest completed.", state="complete")

        metrics = compute_metrics(trades_df, curve_df, backtester.START_EQUITY)

        top_left, top_right = st.columns([1.1, 0.9])

        with top_left:
            st.subheader("Strategy")
            st.json(strategy)

        with top_right:
            st.subheader("Metrics")
            m1, m2, m3 = st.columns(3)
            m1.metric("Final Equity", f"{metrics['final_equity']:.2f}")
            m2.metric("Total Return", f"{metrics['total_return_pct']:.2f}%")
            m3.metric("Win Rate", f"{metrics['win_rate_pct']:.2f}%")

            m4, m5, m6 = st.columns(3)
            m4.metric("Max Drawdown", f"{metrics['max_drawdown_pct']:.2f}%")
            sharpe_text = "n/a" if np.isnan(metrics["sharpe"]) else f"{metrics['sharpe']:.2f}"
            m5.metric("Sharpe", sharpe_text)
            m6.metric("Total Trades", str(metrics["total_trades"]))

        chart_left, chart_right = st.columns(2)

        with chart_left:
            st.plotly_chart(build_equity_figure(curve_df), use_container_width=True)

        with chart_right:
            st.plotly_chart(build_drawdown_figure(curve_df), use_container_width=True)

        st.subheader("Market View")
        st.caption(
            "Opens on the latest candles by default. Drag to pan left, or zoom out to see the full backtest period "
            "with OHLCV candles, entry and exit markers, and every indicator referenced by the strategy."
        )
        st.plotly_chart(
            build_backtest_market_figure(all_data_df, trades_df, strategy, results_df, backtester),
            use_container_width=True,
            config={"scrollZoom": True, "displaylogo": False},
        )

        with st.expander("Trades", expanded=True):
            if trades_df.empty:
                st.info("No closed trades were generated.")
            else:
                st.dataframe(trades_df, use_container_width=True)

        with st.expander("Comparison Table"):
            st.dataframe(results_df, use_container_width=True)

        with st.expander("Equity Curve Data"):
            st.dataframe(curve_df, use_container_width=True)

        with st.expander("Execution Logs"):
            logs_text = logs_buffer.getvalue().strip()
            if logs_text:
                st.code(logs_text)
            else:
                st.caption("No execution logs captured.")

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
        if input_mode == "Natural Language" and generated_strategy_json is not None:
            with st.expander("Generated Strategy JSON", expanded=True):
                st.json(generated_strategy_json)
        logs_text = logs_buffer.getvalue().strip()
        if logs_text:
            with st.expander("Execution Logs", expanded=True):
                st.code(logs_text)


st.markdown("---")
st.caption(f"Frontend file: {Path(__file__).name}")
