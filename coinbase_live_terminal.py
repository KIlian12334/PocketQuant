import importlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import coinbase_live
import coinbase_ws_engine


DEFAULT_LIVE_PRODUCT_ID = "BTC-USD"
DEFAULT_LIVE_INTERVAL = "15m"
DEFAULT_LIVE_REFRESH_SECONDS = 5
DEFAULT_LIVE_CANDLE_LIMIT = 300
DEFAULT_LIVE_ORDER_BOOK_DEPTH = 10
SUPPORTED_LIVE_INTERVALS = tuple(coinbase_live.COINBASE_INTERVAL_TO_GRANULARITY.keys())
DEFAULT_LIVE_STRATEGY = {
    "strategy_id": "coinbase_ema_cross_long",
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
    "risk_management": {
        "stop_loss_pct": 2.5,
        "trailing_tp": {
            "activate_at_pct": 2,
            "lock_in_pct": 0,
            "hard_tp_pct": 8,
        },
    },
}


st.set_page_config(page_title="PocketQuant Coinbase Live Terminal", layout="wide")
st.title("PocketQuant Coinbase Live Terminal")
st.caption(
    "Live Coinbase market monitor with paper-trading execution. "
    "This terminal does not place real orders."
)


def pretty_json(value: dict) -> str:
    return json.dumps(value, indent=2)


def get_ace_editor():
    try:
        module = importlib.import_module("streamlit_ace")
    except ModuleNotFoundError:
        return None
    return getattr(module, "st_ace", None)


def load_backtester_module():
    import backtester_v5

    return importlib.reload(backtester_v5)


@st.cache_resource
def get_live_engine():
    return coinbase_ws_engine.CoinbaseWebsocketPaperEngine()


def ensure_state():
    if "live_strategy_json_text" not in st.session_state:
        st.session_state.live_strategy_json_text = pretty_json(DEFAULT_LIVE_STRATEGY)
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


def _resolve_price_prefix(product_id: str, interval: str) -> str:
    return f"{interval}_{str(product_id).strip().upper()}"


def _derive_market_column(price_prefix: str, field_name: str) -> str:
    return f"{price_prefix}_{field_name}"


def build_live_price_figure(
    all_data_df: pd.DataFrame,
    product_id: str,
    interval: str,
    trades_df: pd.DataFrame,
    final_state: dict,
) -> go.Figure:
    price_prefix = _resolve_price_prefix(product_id, interval)
    open_col = _derive_market_column(price_prefix, "open")
    high_col = _derive_market_column(price_prefix, "high")
    low_col = _derive_market_column(price_prefix, "low")
    close_col = _derive_market_column(price_prefix, "close")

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
        title="Paper Equity Curve",
        xaxis_title="Time",
        yaxis_title="Equity",
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
    )
    return fig


def build_order_book_frame(levels: list[dict]) -> pd.DataFrame:
    if not levels:
        return pd.DataFrame(columns=["price", "size"])
    frame = pd.DataFrame(levels)
    for column in ["price", "size"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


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


ensure_state()

with st.sidebar:
    st.header("Live Settings")
    st.text_input("Coinbase Product ID", key="live_product_id")
    st.selectbox("Interval", options=list(SUPPORTED_LIVE_INTERVALS), key="live_interval")
    st.slider("UI Refresh Every (seconds)", min_value=1, max_value=30, key="live_refresh_seconds")
    st.slider("Candle Lookback", min_value=120, max_value=350, key="live_candle_limit")
    st.slider("Order Book Depth", min_value=5, max_value=25, key="live_order_book_depth")
    st.toggle("Auto Refresh", key="live_auto_refresh")
    engine = get_live_engine()
    if st.button("Refresh Now", use_container_width=True):
        st.rerun()
    if st.button("Restart Low-Latency Engine", use_container_width=True):
        engine.stop()
        st.rerun()
    st.caption(
        "The strategy is remapped onto the selected Coinbase product and interval. "
        "Only single-market strategies are supported in live mode. "
        "The engine processes Coinbase WebSocket market-trade batches continuously in the background."
    )


with st.container(border=True):
    st.subheader("Strategy JSON")
    st.caption(
        "Paste a working PocketQuant strategy. The terminal will remap its single interval/asset "
        "references to the selected Coinbase product and interval."
    )
    ace_editor = get_ace_editor()
    if ace_editor is not None:
        editor_value = ace_editor(
            value=st.session_state.live_strategy_json_text,
            language="json",
            theme="xcode",
            key="live_strategy_json_editor",
            keybinding="vscode",
            font_size=14,
            tab_size=2,
            show_gutter=True,
            show_print_margin=False,
            wrap=True,
            auto_update=True,
            min_lines=18,
            height=420,
        )
        if editor_value is not None:
            st.session_state.live_strategy_json_text = editor_value
    else:
        st.warning(
            "`streamlit-ace` is unavailable in the current Streamlit runtime. "
            f"Interpreter: `{sys.executable}`."
        )
        st.session_state.live_strategy_json_text = st.text_area(
            "Strategy JSON",
            value=st.session_state.live_strategy_json_text,
            height=420,
            key="live_strategy_json_fallback",
        )


refresh_period = (
    f"{int(st.session_state.live_refresh_seconds)}s"
    if st.session_state.live_auto_refresh
    else None
)


@st.fragment(run_every=refresh_period)
def render_live_terminal():
    engine = get_live_engine()
    try:
        strategy_payload = json.loads(st.session_state.live_strategy_json_text)
        product_id = str(st.session_state.live_product_id).strip().upper()
        interval = str(st.session_state.live_interval).strip()
        candle_limit = int(st.session_state.live_candle_limit)
        order_book_depth = int(st.session_state.live_order_book_depth)

        engine.start_or_update(
            strategy_payload,
            product_id,
            interval,
            candle_limit=candle_limit,
            order_book_depth=order_book_depth,
        )
        snapshot = engine.snapshot()
        strategy = snapshot.get("strategy")
        results_df = snapshot.get("results_df", pd.DataFrame())
        all_data_df = snapshot.get("all_data_df", pd.DataFrame())
        trades_df = snapshot.get("trades_df", pd.DataFrame())
        curve_df = snapshot.get("curve_df", pd.DataFrame())
        final_state = snapshot.get("final_state", {}) or {}
        metrics = snapshot.get("metrics", {}) or {}
        signal_state = snapshot.get("signal_state", {}) or {}
        order_book = snapshot.get("order_book", {}) or {"bids": [], "asks": []}

        engine_status = str(snapshot.get("status", "idle")).upper()
        connection_text = "CONNECTED" if snapshot.get("connected") else engine_status
        st.caption(
            "Low-latency mode uses Coinbase Advanced Trade WebSocket market data. "
            "The strategy is re-evaluated continuously from the background engine, while this page only refreshes the view."
        )

        if snapshot.get("error"):
            st.error(str(snapshot["error"]))

        if strategy is None or all_data_df.empty:
            st.info(f"Engine state: `{connection_text}`. Waiting for seeded candles and live WebSocket updates.")
            return

        latest_timestamp = all_data_df.index[-1]
        latest_price = float(snapshot.get("latest_price", np.nan))
        if not np.isfinite(latest_price):
            latest_price = float(final_state.get("mark_price", np.nan))

        spread_absolute = float(snapshot.get("spread_absolute", np.nan))
        spread_bps = float(snapshot.get("spread_bps", np.nan))
        entry_signal = bool(signal_state.get("entry_allowed", False))
        pause_signal = bool(signal_state.get("pause_allowed", False))
        exit_signal = bool(signal_state.get("exit_allowed", False))
        signal_label = resolve_live_signal_label(
            entry_signal,
            pause_signal,
            exit_signal,
            int(final_state.get("open_trade_count", 0)),
        )
        update_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        top_left, top_right = st.columns([1.1, 0.9])

        with top_left:
            st.subheader("Live Strategy")
            st.json(strategy)

        with top_right:
            st.subheader("Engine + Paper State")
            a1, a2, a3, a4 = st.columns(4)
            a1.metric("Last Price", f"{latest_price:,.2f}" if np.isfinite(latest_price) else "n/a")
            a2.metric(
                "24h Change",
                (
                    f"{float(snapshot.get('price_change_24h_pct', np.nan)):.2f}%"
                    if np.isfinite(float(snapshot.get("price_change_24h_pct", np.nan)))
                    else "n/a"
                ),
            )
            a3.metric("Spread", f"{spread_absolute:.4f}" if np.isfinite(spread_absolute) else "n/a")
            a4.metric("Spread Bps", f"{spread_bps:.4f}" if np.isfinite(spread_bps) else "n/a")

            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Signal", signal_label)
            b2.metric("Engine", connection_text)
            avg_entry_price = float(final_state.get("avg_entry_price", np.nan))
            b3.metric("Avg Entry", f"{avg_entry_price:,.2f}" if np.isfinite(avg_entry_price) else "n/a")
            b4.metric("Open PnL", f"{float(final_state.get('open_pnl', 0.0)):,.2f}")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Paper Equity", f"{float(metrics.get('final_equity', np.nan)):,.2f}")
            c2.metric("Total Return", f"{float(metrics.get('total_return_pct', 0.0)):.2f}%")
            c3.metric("Max Drawdown", f"{float(metrics.get('max_drawdown_pct', 0.0)):.2f}%")
            sharpe_value = float(metrics.get("sharpe", np.nan))
            c4.metric("Sharpe", "n/a" if np.isnan(sharpe_value) else f"{sharpe_value:.2f}")

            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Open Trades", str(int(final_state.get("open_trade_count", 0))))
            d2.metric("Trades Processed", str(int(snapshot.get("processed_trade_count", 0))))
            d3.metric("WS Messages", str(int(snapshot.get("processed_message_count", 0))))
            eval_ms = float(snapshot.get("last_eval_duration_ms", np.nan))
            d4.metric("Eval Latency", f"{eval_ms:.1f} ms" if np.isfinite(eval_ms) else "n/a")

            st.caption(
                f"Latest candle: `{latest_timestamp.strftime('%Y-%m-%d %H:%M:%S UTC')}` | "
                f"Last UI refresh: `{update_timestamp}`"
            )
            st.caption(
                f"Last WS message: `{coinbase_live.format_iso_timestamp(snapshot.get('last_message_time'))}` | "
                f"Last heartbeat: `{coinbase_live.format_iso_timestamp(snapshot.get('last_heartbeat_time'))}` | "
                f"Last trade batch: `{coinbase_live.format_iso_timestamp(snapshot.get('last_trade_time'))}`"
            )

        chart_left, chart_right = st.columns(2)
        with chart_left:
            st.plotly_chart(
                build_live_price_figure(all_data_df, product_id, interval, trades_df, final_state),
                use_container_width=True,
            )
        with chart_right:
            st.plotly_chart(build_equity_figure(curve_df), use_container_width=True)

        summary_left, summary_right = st.columns([1.15, 0.85])
        with summary_left:
            with st.expander("Signals + Runtime State", expanded=True):
                signal_frame = pd.DataFrame(
                    [
                        {"name": "entry_allowed", "value": entry_signal},
                        {"name": "pause_allowed", "value": pause_signal},
                        {"name": "exit_allowed", "value": exit_signal},
                        {"name": "setup_active", "value": bool(final_state.get("setup_active", False))},
                        {"name": "halted", "value": bool(final_state.get("halted", False))},
                        {"name": "setup_trade_count", "value": int(final_state.get("setup_trade_count", 0))},
                        {"name": "used_margin", "value": float(final_state.get("used_margin", 0.0))},
                        {"name": "free_margin", "value": float(final_state.get("free_margin", 0.0))},
                        {"name": "heartbeat_counter", "value": str(snapshot.get("heartbeat_counter", ""))},
                        {"name": "evaluation_count", "value": int(snapshot.get("evaluation_count", 0))},
                    ]
                )
                st.dataframe(signal_frame, use_container_width=True, hide_index=True)

            with st.expander("Order Book", expanded=True):
                bids_col, asks_col = st.columns(2)
                with bids_col:
                    st.caption("Bids")
                    st.dataframe(
                        build_order_book_frame(order_book.get("bids", [])),
                        use_container_width=True,
                        hide_index=True,
                    )
                with asks_col:
                    st.caption("Asks")
                    st.dataframe(
                        build_order_book_frame(order_book.get("asks", [])),
                        use_container_width=True,
                        hide_index=True,
                    )

        with summary_right:
            with st.expander("Closed Trades", expanded=True):
                if trades_df.empty:
                    st.info("No paper trades have closed in the current live window.")
                else:
                    st.dataframe(trades_df.tail(30), use_container_width=True)

            with st.expander("Open Trade Snapshot", expanded=True):
                open_trade_frame = pd.DataFrame(final_state.get("open_trades", []))
                if open_trade_frame.empty:
                    st.info("No paper trades are currently open.")
                else:
                    st.dataframe(open_trade_frame, use_container_width=True)

        with st.expander("Remapped Strategy JSON"):
            st.json(strategy)

        with st.expander("Comparison Table"):
            st.dataframe(results_df, use_container_width=True)

        with st.expander("Latest Market Data"):
            st.dataframe(all_data_df.tail(50), use_container_width=True)

    except json.JSONDecodeError as exc:
        st.error(f"Invalid strategy JSON: {exc}")
    except Exception as exc:
        st.error(str(exc))


render_live_terminal()

st.markdown("---")
st.caption(f"Terminal file: {Path(__file__).name}")
