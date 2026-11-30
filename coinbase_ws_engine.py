import copy
import contextlib
import importlib
import io
import json
import threading
import time
import traceback
import uuid
import warnings

import numpy as np
import pandas as pd
from websockets.sync.client import connect

import coinbase_live


COINBASE_WS_URL = "wss://advanced-trade-ws.coinbase.com"
COINBASE_WS_RECONNECT_SECONDS = 2.0


def _compute_metrics(trades_df: pd.DataFrame, curve_df: pd.DataFrame, start_equity: float) -> dict:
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


def _utc_now_timestamp() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


class CoinbaseWebsocketPaperEngine:
    def __init__(self):
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = None
        self._generation = 0
        self._config_signature = None
        self._config = None
        self._state = self._build_idle_state()

    def _build_idle_state(self) -> dict:
        return {
            "status": "idle",
            "connected": False,
            "error": "",
            "product_id": "",
            "interval": "",
            "update_frequency_ms": 30_000,
            "latest_price": np.nan,
            "best_bid": np.nan,
            "best_ask": np.nan,
            "spread_absolute": np.nan,
            "spread_bps": np.nan,
            "price_change_24h_pct": np.nan,
            "volume_24h": np.nan,
            "last_trade_time": None,
            "last_message_time": None,
            "last_eval_time": None,
            "last_heartbeat_time": None,
            "heartbeat_counter": "",
            "processed_trade_count": 0,
            "processed_message_count": 0,
            "evaluation_count": 0,
            "last_eval_duration_ms": np.nan,
            "strategy": None,
            "results_df": pd.DataFrame(),
            "all_data_df": pd.DataFrame(),
            "trades_df": pd.DataFrame(),
            "curve_df": pd.DataFrame(),
            "final_state": {},
            "metrics": {},
            "signal_state": {},
            "order_book": {"bids": [], "asks": []},
            "connection_started_at": None,
        }

    def _normalize_config(
        self,
        strategy_payload,
        product_id: str,
        interval: str,
        candle_limit: int,
        order_book_depth: int,
        evaluation_interval_seconds: float,
    ) -> dict:
        if isinstance(strategy_payload, str):
            strategy_payload = json.loads(strategy_payload)

        normalized = {
            "strategy_payload": strategy_payload,
            "product_id": str(product_id).strip().upper(),
            "interval": str(interval).strip(),
            "candle_limit": int(candle_limit),
            "order_book_depth": int(order_book_depth),
            "evaluation_interval_seconds": max(1.0, float(evaluation_interval_seconds)),
        }
        if normalized["interval"] not in coinbase_live.COINBASE_INTERVAL_TO_PANDAS_FREQ:
            supported = ", ".join(coinbase_live.COINBASE_INTERVAL_TO_PANDAS_FREQ)
            raise ValueError(
                f"Unsupported live interval '{normalized['interval']}'. Choose one of: {supported}."
            )
        return normalized

    def _config_to_signature(self, config: dict) -> str:
        return json.dumps(
            {
                "strategy_payload": config["strategy_payload"],
                "product_id": config["product_id"],
                "interval": config["interval"],
                "candle_limit": config["candle_limit"],
                "order_book_depth": config["order_book_depth"],
                "evaluation_interval_seconds": config["evaluation_interval_seconds"],
            },
            sort_keys=True,
        )

    def start_or_update(
        self,
        strategy_payload,
        product_id: str,
        interval: str,
        candle_limit: int = 300,
        order_book_depth: int = 10,
        evaluation_interval_seconds: float = 30.0,
    ):
        config = self._normalize_config(
            strategy_payload,
            product_id,
            interval,
            candle_limit,
            order_book_depth,
            evaluation_interval_seconds,
        )
        signature = self._config_to_signature(config)

        should_restart = False
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                should_restart = True
            elif signature != self._config_signature:
                should_restart = True

        if not should_restart:
            return

        self.stop()

        with self._lock:
            self._stop_event = threading.Event()
            self._generation += 1
            generation = self._generation
            self._config = copy.deepcopy(config)
            self._config_signature = signature
            self._state = self._build_idle_state()
            self._state.update(
                {
                    "status": "starting",
                    "product_id": config["product_id"],
                    "interval": config["interval"],
                    "update_frequency_ms": int(config["evaluation_interval_seconds"] * 1000),
                }
            )
            self._thread = threading.Thread(
                target=self._run_engine,
                args=(generation, copy.deepcopy(config), self._stop_event),
                daemon=True,
                name=f"coinbase-ws-engine-{generation}",
            )
            self._thread.start()

    def stop(self):
        thread = None
        stop_event = None
        with self._lock:
            thread = self._thread
            stop_event = self._stop_event
            self._thread = None
            self._config_signature = None
            self._config = None
        if stop_event is not None:
            stop_event.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=5)
        with self._lock:
            if self._thread is None:
                self._state["status"] = "stopped"
                self._state["connected"] = False

    def snapshot(self) -> dict:
        with self._lock:
            state = copy.deepcopy(self._state)
            if isinstance(self._state.get("results_df"), pd.DataFrame):
                state["results_df"] = self._state["results_df"].copy(deep=True)
            if isinstance(self._state.get("all_data_df"), pd.DataFrame):
                state["all_data_df"] = self._state["all_data_df"].copy(deep=True)
            if isinstance(self._state.get("trades_df"), pd.DataFrame):
                state["trades_df"] = self._state["trades_df"].copy(deep=True)
            if isinstance(self._state.get("curve_df"), pd.DataFrame):
                state["curve_df"] = self._state["curve_df"].copy(deep=True)
            return state

    def _update_state(self, generation: int, **updates):
        with self._lock:
            if generation != self._generation:
                return
            self._state.update(updates)

    def _run_engine(self, generation: int, config: dict, stop_event: threading.Event):
        while not stop_event.is_set():
            try:
                self._run_session(generation, config, stop_event)
            except Exception as exc:
                error_text = f"{exc}\n\n{traceback.format_exc()}"
                self._update_state(
                    generation,
                    status="error",
                    connected=False,
                    error=error_text,
                )
                print(
                    f"Coinbase engine error for {config.get('product_id')} "
                    f"{config.get('interval')}: {error_text}",
                    flush=True,
                )
            if stop_event.is_set():
                break
            self._update_state(generation, status="reconnecting", connected=False)
            stop_event.wait(COINBASE_WS_RECONNECT_SECONDS)

    def _run_session(self, generation: int, config: dict, stop_event: threading.Event):
        import backtester_v5

        backtester = importlib.reload(backtester_v5)
        runtime = coinbase_live.prepare_live_strategy_runtime(
            backtester,
            config["strategy_payload"],
            config["product_id"],
            config["interval"],
            candle_limit=config["candle_limit"],
        )

        strategy = runtime["strategy"]
        results_df = runtime["results_df"]
        indicators_for_calculation = runtime["indicators_for_calculation"]
        market_df = runtime["market_df"]
        price_prefix = f"{config['interval']}_{config['product_id']}"
        price_col = f"{price_prefix}_close"
        book_state = {"bids": {}, "asks": {}}
        latest_snapshot = coinbase_live.fetch_public_product_snapshot(config["product_id"])
        initial_book = coinbase_live.fetch_public_product_book(
            config["product_id"],
            limit=config["order_book_depth"],
        )
        for side_name, book_key in (("bids", "bids"), ("asks", "asks")):
            for level in initial_book.get("pricebook", {}).get(side_name, []):
                price = pd.to_numeric(level.get("price"), errors="coerce")
                size = pd.to_numeric(level.get("size"), errors="coerce")
                if pd.notna(price) and pd.notna(size) and float(size) > 0:
                    book_state[book_key][float(price)] = float(size)

        evaluation = self._evaluate_strategy(
            backtester,
            strategy,
            results_df,
            indicators_for_calculation,
            market_df,
            price_col,
        )

        seed_cutoff = _utc_now_timestamp()
        processed_trade_count = 0
        processed_message_count = 0
        evaluation_count = 1
        last_evaluation_monotonic = time.monotonic()
        last_trade_time = None
        latest_price = float(latest_snapshot.get("price") or evaluation["latest_price"] or np.nan)
        price_change_24h_pct = float(latest_snapshot.get("price_percentage_change_24h") or np.nan)
        volume_24h = float(latest_snapshot.get("volume_24h") or np.nan)

        self._update_state(
            generation,
            status="connecting",
            connected=False,
            error="",
            product_id=config["product_id"],
            interval=config["interval"],
            strategy=copy.deepcopy(strategy),
            results_df=results_df.copy(deep=True),
            all_data_df=evaluation["all_data_df"].copy(deep=True),
            trades_df=evaluation["trades_df"].copy(deep=True),
            curve_df=evaluation["curve_df"].copy(deep=True),
            final_state=copy.deepcopy(evaluation["final_state"]),
            metrics=copy.deepcopy(evaluation["metrics"]),
            signal_state=copy.deepcopy(evaluation["signal_state"]),
            latest_price=latest_price,
            best_bid=(
                max(book_state["bids"].keys())
                if book_state["bids"]
                else np.nan
            ),
            best_ask=(
                min(book_state["asks"].keys())
                if book_state["asks"]
                else np.nan
            ),
            spread_absolute=pd.to_numeric(initial_book.get("spread_absolute"), errors="coerce"),
            spread_bps=pd.to_numeric(initial_book.get("spread_bps"), errors="coerce"),
            price_change_24h_pct=price_change_24h_pct,
            volume_24h=volume_24h,
            evaluation_count=evaluation_count,
            last_eval_duration_ms=evaluation["eval_duration_ms"],
            last_eval_time=evaluation["evaluated_at"],
            connection_started_at=_utc_now_timestamp(),
            order_book=self._format_order_book(book_state, config["order_book_depth"]),
        )

        with connect(
            COINBASE_WS_URL,
            open_timeout=10,
            close_timeout=2,
            ping_interval=20,
            ping_timeout=20,
            max_size=None,
        ) as ws:
            ws.send(json.dumps({"type": "subscribe", "channel": "heartbeats"}))
            ws.send(
                json.dumps(
                    {
                        "type": "subscribe",
                        "channel": "ticker",
                        "product_ids": [config["product_id"]],
                    }
                )
            )
            ws.send(
                json.dumps(
                    {
                        "type": "subscribe",
                        "channel": "market_trades",
                        "product_ids": [config["product_id"]],
                    }
                )
            )
            ws.send(
                json.dumps(
                    {
                        "type": "subscribe",
                        "channel": "level2",
                        "product_ids": [config["product_id"]],
                    }
                )
            )

            self._update_state(generation, status="connected", connected=True)

            for raw_message in ws:
                if stop_event.is_set():
                    break

                processed_message_count += 1
                payload = json.loads(raw_message)
                channel = str(payload.get("channel", "")).strip().lower()
                now_ts = _utc_now_timestamp()
                self._update_state(
                    generation,
                    last_message_time=now_ts,
                    processed_message_count=processed_message_count,
                )

                if channel == "heartbeats":
                    heartbeat_counter, heartbeat_time = self._extract_heartbeat(payload)
                    self._update_state(
                        generation,
                        heartbeat_counter=heartbeat_counter,
                        last_heartbeat_time=heartbeat_time or now_ts,
                    )
                    continue

                if channel == "ticker":
                    ticker_state = self._extract_ticker_state(payload)
                    if ticker_state:
                        latest_price = ticker_state.get("price", latest_price)
                        best_bid = ticker_state.get("best_bid", np.nan)
                        best_ask = ticker_state.get("best_ask", np.nan)
                        spread_absolute = (
                            float(best_ask - best_bid)
                            if np.isfinite(best_bid) and np.isfinite(best_ask)
                            else np.nan
                        )
                        spread_bps = (
                            float((spread_absolute / latest_price) * 10000.0)
                            if np.isfinite(spread_absolute) and np.isfinite(latest_price) and latest_price > 0
                            else np.nan
                        )
                        price_change_24h_pct = ticker_state.get("price_change_24h_pct", price_change_24h_pct)
                        volume_24h = ticker_state.get("volume_24h", volume_24h)
                        self._update_state(
                            generation,
                            latest_price=latest_price,
                            best_bid=best_bid,
                            best_ask=best_ask,
                            spread_absolute=spread_absolute,
                            spread_bps=spread_bps,
                            price_change_24h_pct=price_change_24h_pct,
                            volume_24h=volume_24h,
                        )
                    continue

                if channel in {"level2", "l2_data"}:
                    self._apply_level2_updates(book_state, payload)
                    self._update_state(
                        generation,
                        order_book=self._format_order_book(book_state, config["order_book_depth"]),
                    )
                    continue

                if channel == "market_trades":
                    new_trade_applied = False
                    for trade in self._extract_market_trades(payload):
                        trade_time = pd.Timestamp(trade["time"], tz="UTC")
                        if trade_time <= seed_cutoff:
                            continue
                        if last_trade_time is not None and trade_time <= last_trade_time:
                            continue
                        if self._apply_trade_to_market_df(market_df, config["interval"], price_prefix, trade):
                            processed_trade_count += 1
                            last_trade_time = trade_time
                            latest_price = float(trade["price"])
                            new_trade_applied = True

                    if not new_trade_applied:
                        continue

                    self._update_state(
                        generation,
                        status="connected",
                        connected=True,
                        latest_price=latest_price,
                        processed_trade_count=processed_trade_count,
                        last_trade_time=last_trade_time,
                    )
                    now_monotonic = time.monotonic()
                    if (
                        now_monotonic - last_evaluation_monotonic
                        < float(config["evaluation_interval_seconds"])
                    ):
                        continue
                    last_evaluation_monotonic = now_monotonic

                    evaluation_count += 1
                    evaluation = self._evaluate_strategy(
                        backtester,
                        strategy,
                        results_df,
                        indicators_for_calculation,
                        market_df,
                        price_col,
                    )
                    metrics = evaluation["metrics"]
                    metrics["final_equity"] = float(evaluation["final_state"]["equity"])
                    metrics["total_return_pct"] = (
                        ((float(evaluation["final_state"]["equity"]) / float(backtester.START_EQUITY)) - 1.0) * 100.0
                        if backtester.START_EQUITY
                        else 0.0
                    )

                    current_order_book = self._format_order_book(book_state, config["order_book_depth"])
                    best_bid = current_order_book["bids"][0]["price"] if current_order_book["bids"] else self._state.get("best_bid", np.nan)
                    best_ask = current_order_book["asks"][0]["price"] if current_order_book["asks"] else self._state.get("best_ask", np.nan)
                    spread_absolute = (
                        float(best_ask - best_bid)
                        if np.isfinite(best_bid) and np.isfinite(best_ask)
                        else self._state.get("spread_absolute", np.nan)
                    )
                    spread_bps = (
                        float((spread_absolute / latest_price) * 10000.0)
                        if np.isfinite(spread_absolute) and np.isfinite(latest_price) and latest_price > 0
                        else self._state.get("spread_bps", np.nan)
                    )

                    self._update_state(
                        generation,
                        status="connected",
                        connected=True,
                        latest_price=latest_price,
                        best_bid=best_bid,
                        best_ask=best_ask,
                        spread_absolute=spread_absolute,
                        spread_bps=spread_bps,
                        processed_trade_count=processed_trade_count,
                        evaluation_count=evaluation_count,
                        last_trade_time=last_trade_time,
                        last_eval_time=evaluation["evaluated_at"],
                        last_eval_duration_ms=evaluation["eval_duration_ms"],
                        all_data_df=evaluation["all_data_df"].copy(deep=True),
                        trades_df=evaluation["trades_df"].copy(deep=True),
                        curve_df=evaluation["curve_df"].copy(deep=True),
                        final_state=copy.deepcopy(evaluation["final_state"]),
                        metrics=copy.deepcopy(metrics),
                        signal_state=copy.deepcopy(evaluation["signal_state"]),
                        order_book=current_order_book,
                    )

    def _evaluate_strategy(
        self,
        backtester,
        strategy: dict,
        results_df: pd.DataFrame,
        indicators_for_calculation: list[dict],
        market_df: pd.DataFrame,
        price_col: str,
    ) -> dict:
        started = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            with contextlib.redirect_stdout(io.StringIO()):
                all_data_df = coinbase_live.apply_strategy_to_market_data(
                    backtester,
                    strategy,
                    results_df,
                    indicators_for_calculation,
                    market_df,
                )

        original_price_col = backtester.PRICE_COL
        backtester.PRICE_COL = price_col
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                with contextlib.redirect_stdout(io.StringIO()):
                    trades_df, curve_df, final_state = backtester.run_backtest(
                        all_data_df,
                        strategy_payload=strategy,
                        close_open_trades_at_end=False,
                        return_state=True,
                    )
        finally:
            backtester.PRICE_COL = original_price_col

        metrics = _compute_metrics(trades_df, curve_df, backtester.START_EQUITY)
        latest_row = all_data_df.iloc[-1]
        evaluated_at = _utc_now_timestamp()
        return {
            "all_data_df": all_data_df,
            "trades_df": trades_df,
            "curve_df": curve_df,
            "final_state": final_state,
            "metrics": metrics,
            "signal_state": {
                "entry_allowed": bool(latest_row.get("entry_allowed", False)),
                "pause_allowed": bool(latest_row.get("pause_allowed", False)),
                "exit_allowed": bool(latest_row.get("exit_allowed", False)),
            },
            "latest_price": float(all_data_df[price_col].iloc[-1]),
            "eval_duration_ms": float((time.perf_counter() - started) * 1000.0),
            "evaluated_at": evaluated_at,
        }

    def _extract_heartbeat(self, payload: dict) -> tuple[str, pd.Timestamp | None]:
        for event in payload.get("events", []):
            heartbeat_counter = str(event.get("heartbeat_counter", "")).strip()
            current_time = event.get("current_time")
            timestamp = None
            if current_time:
                try:
                    timestamp = pd.to_datetime(current_time, utc=True)
                except Exception:
                    timestamp = None
            return heartbeat_counter, timestamp
        return "", None

    def _extract_ticker_state(self, payload: dict) -> dict:
        for event in payload.get("events", []):
            tickers = event.get("tickers", [])
            for ticker in tickers:
                price = pd.to_numeric(ticker.get("price"), errors="coerce")
                best_bid = pd.to_numeric(ticker.get("best_bid"), errors="coerce")
                best_ask = pd.to_numeric(ticker.get("best_ask"), errors="coerce")
                price_change_24h_pct = pd.to_numeric(ticker.get("price_percent_chg_24_h"), errors="coerce")
                volume_24h = pd.to_numeric(ticker.get("volume_24_h"), errors="coerce")
                return {
                    "price": float(price) if pd.notna(price) else np.nan,
                    "best_bid": float(best_bid) if pd.notna(best_bid) else np.nan,
                    "best_ask": float(best_ask) if pd.notna(best_ask) else np.nan,
                    "price_change_24h_pct": float(price_change_24h_pct) if pd.notna(price_change_24h_pct) else np.nan,
                    "volume_24h": float(volume_24h) if pd.notna(volume_24h) else np.nan,
                }
        return {}

    def _extract_market_trades(self, payload: dict) -> list[dict]:
        trades = []
        for event in payload.get("events", []):
            for trade in event.get("trades", []):
                if not trade.get("time") or trade.get("price") is None:
                    continue
                trades.append(trade)
        trades.sort(key=lambda item: item["time"])
        return trades

    def _apply_level2_updates(self, book_state: dict, payload: dict):
        for event in payload.get("events", []):
            for update in event.get("updates", []):
                side = str(update.get("side", "")).strip().lower()
                price = pd.to_numeric(update.get("price_level"), errors="coerce")
                quantity = pd.to_numeric(update.get("new_quantity"), errors="coerce")
                if side not in {"bid", "ask"} or pd.isna(price) or pd.isna(quantity):
                    continue
                book_side = book_state["bids"] if side == "bid" else book_state["asks"]
                price_value = float(price)
                quantity_value = float(quantity)
                if quantity_value <= 0:
                    book_side.pop(price_value, None)
                else:
                    book_side[price_value] = quantity_value

    def _format_order_book(self, book_state: dict, depth: int) -> dict:
        bids = [
            {"price": float(price), "size": float(size)}
            for price, size in sorted(book_state["bids"].items(), key=lambda item: item[0], reverse=True)[:depth]
        ]
        asks = [
            {"price": float(price), "size": float(size)}
            for price, size in sorted(book_state["asks"].items(), key=lambda item: item[0])[:depth]
        ]
        return {"bids": bids, "asks": asks}

    def _apply_trade_to_market_df(
        self,
        market_df: pd.DataFrame,
        interval: str,
        price_prefix: str,
        trade: dict,
    ) -> bool:
        freq = coinbase_live.COINBASE_INTERVAL_TO_PANDAS_FREQ[interval]
        trade_time = pd.Timestamp(trade["time"], tz="UTC")
        bucket_start = trade_time.floor(freq)
        price = float(trade["price"])
        size = float(trade.get("size", 0.0) or 0.0)

        open_col = f"{price_prefix}_open"
        high_col = f"{price_prefix}_high"
        low_col = f"{price_prefix}_low"
        close_col = f"{price_prefix}_close"
        volume_col = f"{price_prefix}_volume"

        if market_df.empty:
            market_df.loc[bucket_start, [open_col, high_col, low_col, close_col, volume_col]] = [
                price,
                price,
                price,
                price,
                size,
            ]
            market_df.sort_index(inplace=True)
            return True

        last_index = market_df.index[-1]
        if bucket_start < last_index:
            return False

        if bucket_start == last_index:
            market_df.at[bucket_start, high_col] = max(float(market_df.at[bucket_start, high_col]), price)
            market_df.at[bucket_start, low_col] = min(float(market_df.at[bucket_start, low_col]), price)
            market_df.at[bucket_start, close_col] = price
            market_df.at[bucket_start, volume_col] = float(market_df.at[bucket_start, volume_col]) + size
            return True

        next_bucket = pd.date_range(
            start=last_index,
            end=bucket_start,
            freq=freq,
            inclusive="right",
        )
        previous_close = float(market_df.iloc[-1][close_col])

        for missing_bucket in next_bucket[:-1]:
            market_df.loc[missing_bucket, [open_col, high_col, low_col, close_col, volume_col]] = [
                previous_close,
                previous_close,
                previous_close,
                previous_close,
                0.0,
            ]

        market_df.loc[bucket_start, [open_col, high_col, low_col, close_col, volume_col]] = [
            previous_close,
            max(previous_close, price),
            min(previous_close, price),
            price,
            size,
        ]
        market_df.sort_index(inplace=True)
        return True


class CoinbaseMultiStrategyManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._deployments: dict[str, dict] = {}

    def deploy_strategy(
        self,
        *,
        strategy_payload,
        product_id: str,
        interval: str,
        candle_limit: int = 300,
        order_book_depth: int = 10,
        source_label: str = "",
        portfolio_name: str = "",
        library_id: str = "",
        deployment_id: str | None = None,
        evaluation_interval_seconds: float = 30.0,
    ) -> str:
        resolved_deployment_id = str(deployment_id or uuid.uuid4().hex)
        created_at = _utc_now_timestamp()
        strategy_id = str(getattr(strategy_payload, "get", lambda *_: "Strategy")("strategy_id", "Strategy")).strip() or "Strategy"

        with self._lock:
            record = self._deployments.get(resolved_deployment_id)
            if record is None:
                record = {
                    "engine": CoinbaseWebsocketPaperEngine(),
                    "meta": {},
                }
                self._deployments[resolved_deployment_id] = record

            record["meta"] = {
                "deployment_id": resolved_deployment_id,
                "source_label": str(source_label).strip() or "Strategy",
                "portfolio_name": str(portfolio_name).strip(),
                "library_id": str(library_id).strip(),
                "strategy_payload": copy.deepcopy(strategy_payload),
                "strategy_id": strategy_id,
                "product_id": str(product_id).strip().upper(),
                "interval": str(interval).strip(),
                "candle_limit": int(candle_limit),
                "order_book_depth": int(order_book_depth),
                "evaluation_interval_seconds": max(1.0, float(evaluation_interval_seconds)),
                "deployed_at": created_at,
                "active": True,
            }
            engine = record["engine"]

        engine.start_or_update(
            strategy_payload,
            product_id,
            interval,
            candle_limit=candle_limit,
            order_book_depth=order_book_depth,
            evaluation_interval_seconds=evaluation_interval_seconds,
        )
        return resolved_deployment_id

    def stop(self, deployment_id: str):
        record = None
        with self._lock:
            record = self._deployments.pop(str(deployment_id), None)
        if record is not None:
            record["engine"].stop()

    def set_active(self, deployment_id: str, active: bool):
        deployment_key = str(deployment_id)
        with self._lock:
            record = self._deployments.get(deployment_key)
            if record is None:
                return
            record["meta"]["active"] = bool(active)
            meta = copy.deepcopy(record["meta"])
            engine = record["engine"]

        if active:
            engine.start_or_update(
                meta["strategy_payload"],
                meta["product_id"],
                meta["interval"],
                candle_limit=int(meta["candle_limit"]),
                order_book_depth=int(meta["order_book_depth"]),
                evaluation_interval_seconds=float(meta.get("evaluation_interval_seconds", 30.0)),
            )
        else:
            engine.stop()

    def remove(self, deployment_id: str):
        record = None
        with self._lock:
            record = self._deployments.pop(str(deployment_id), None)
        if record is not None:
            record["engine"].stop()

    def stop_all(self):
        with self._lock:
            deployment_ids = list(self._deployments.keys())
        for deployment_id in deployment_ids:
            self.stop(deployment_id)

    def snapshot_all(self) -> list[dict]:
        with self._lock:
            records = [
                (
                    deployment_id,
                    record["meta"].copy(),
                    record["engine"],
                )
                for deployment_id, record in self._deployments.items()
            ]

        snapshots = []
        for deployment_id, meta, engine in records:
            snapshot = engine.snapshot()
            snapshots.append(
                {
                    "deployment_id": deployment_id,
                    "meta": meta,
                    "snapshot": snapshot,
                }
            )

        snapshots.sort(
            key=lambda item: item["meta"].get("deployed_at") or pd.Timestamp.min.tz_localize("UTC"),
            reverse=True,
        )
        return snapshots
