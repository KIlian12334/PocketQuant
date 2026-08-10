from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

import numpy as np
import pandas as pd

from backtester_v5 import build_backtest_inputs, run_backtest
from quant_script import compile_litescript


@dataclass
class BacktestArtifact:
    strategy: dict[str, Any]
    results_df: pd.DataFrame
    market_df: pd.DataFrame
    trades_df: pd.DataFrame
    curve_df: pd.DataFrame
    metrics: dict[str, Any]


def compute_metrics(
    trades_df: pd.DataFrame,
    curve_df: pd.DataFrame,
    *,
    start_equity: float = 10_000.0,
) -> dict[str, Any]:
    equity = curve_df.get("equity", pd.Series(dtype=float)).dropna()
    final_equity = float(equity.iloc[-1]) if len(equity) else start_equity
    total_return = (final_equity / start_equity - 1.0) * 100.0
    pnl = trades_df.get("pnl_net_approx", pd.Series(dtype=float))
    win_rate = float((pnl > 0).mean() * 100.0) if len(pnl) else 0.0

    if len(equity):
        drawdown = (equity / equity.cummax() - 1.0) * 100.0
        max_drawdown = float(drawdown.min())
        returns = equity.pct_change().dropna()
        std = float(returns.std(ddof=0)) if len(returns) > 1 else 0.0
        sharpe = float(np.sqrt(252.0) * returns.mean() / std) if std else None
    else:
        max_drawdown = 0.0
        sharpe = None

    return {
        "start_equity": round(start_equity, 2),
        "final_equity": round(final_equity, 2),
        "total_return_pct": round(total_return, 4),
        "max_drawdown_pct": round(max_drawdown, 4),
        "total_trades": int(len(trades_df)),
        "win_rate_pct": round(win_rate, 4),
        "sharpe": round(sharpe, 4) if sharpe is not None and math.isfinite(sharpe) else None,
    }


def run_litescript(
    source: str,
    *,
    market_data_fetcher: Callable[[list[str]], pd.DataFrame] | None = None,
) -> BacktestArtifact:
    """Use the unchanged LiteScript -> DSL -> deterministic engine path."""
    strategy = compile_litescript(source, validate=True)
    strategy, results_df, market_df = build_backtest_inputs(
        strategy,
        market_data_fetcher=market_data_fetcher,
    )
    trades_df, curve_df = run_backtest(market_df, strategy_payload=strategy)
    metrics = compute_metrics(trades_df, curve_df)
    return BacktestArtifact(
        strategy=strategy,
        results_df=results_df,
        market_df=market_df,
        trades_df=trades_df,
        curve_df=curve_df,
        metrics=metrics,
    )


def assert_publishable(artifact: BacktestArtifact) -> None:
    """Reject unusable output, never merely unattractive output."""
    if artifact.market_df.empty or artifact.curve_df.empty:
        raise ValueError("Backtest produced no aligned market/equity rows.")
    if artifact.metrics["total_trades"] < 1:
        raise ValueError("Backtest produced no closed trades; retry with a testable rule.")
