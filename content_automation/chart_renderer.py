from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from .backtest_runner import BacktestArtifact


INK = "#101114"
MUTED = "#747983"
GRID = "#e7e9ed"
BLUE = "#315efb"
GREEN = "#15966f"
RED = "#d94b55"


def _execution_prefix(strategy: dict[str, Any], frame: pd.DataFrame) -> str:
    explicit = str(strategy.get("execution_price_col", ""))
    if explicit.endswith("_close") and explicit in frame.columns:
        return explicit[:-6]
    closes = [str(c) for c in frame.columns if str(c).endswith("_close")]
    if not closes:
        raise ValueError("No OHLC close column is available for chart rendering.")
    return closes[0][:-6]


def render_backtest_images(artifact: BacktestArtifact, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    equity_path = out_dir / "equity.png"
    chart_path = out_dir / "chart_suite.png"
    _render_equity(artifact, equity_path)
    _render_chart(artifact, chart_path)
    return [equity_path, chart_path]


def _render_equity(artifact: BacktestArtifact, path: Path) -> None:
    series = artifact.curve_df["equity"].dropna()
    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=160)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.plot(series.index, series.values, color=BLUE, linewidth=2.2)
    ax.fill_between(series.index, series.values, series.min(), color=BLUE, alpha=0.07)
    ax.set_title(
        "Historical equity curve",
        loc="left",
        fontsize=19,
        fontweight="bold",
        color=INK,
        pad=14,
    )
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)
    fig.tight_layout(pad=2)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _render_chart(artifact: BacktestArtifact, path: Path) -> None:
    df = artifact.market_df
    prefix = _execution_prefix(artifact.strategy, df)
    cols = {name: f"{prefix}_{name}" for name in ("open", "high", "low", "close")}
    if not all(value in df.columns for value in cols.values()):
        raise ValueError(f"Incomplete OHLC data for {prefix}.")

    end = len(df)
    if len(artifact.trades_df):
        last_exit = int(artifact.trades_df["exit_i"].max())
        end = min(len(df), last_exit + 30)
    start = max(0, end - 220)
    window = df.iloc[start:end]
    x = np.arange(len(window))

    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=160)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    for pos, (_, row) in enumerate(window.iterrows()):
        o, h, l, c = (float(row[cols[k]]) for k in ("open", "high", "low", "close"))
        color = GREEN if c >= o else RED
        ax.vlines(pos, l, h, color=color, linewidth=0.7, alpha=0.9)
        bottom = min(o, c)
        height = max(abs(c - o), max(abs(c), 1.0) * 0.0001)
        ax.add_patch(Rectangle((pos - 0.31, bottom), 0.62, height,
                               facecolor=color, edgecolor=color, linewidth=0.4))

    for _, trade in artifact.trades_df.iterrows():
        entry_i, exit_i = int(trade["entry_i"]), int(trade["exit_i"])
        if exit_i < start or entry_i >= end:
            continue
        ex, xx = entry_i - start, exit_i - start
        pnl = float(trade.get("pnl_net_approx", trade.get("pnl_raw", 0.0)))
        color = GREEN if pnl > 0 else RED
        ax.scatter([ex], [float(trade["entry_price"])], marker="^", s=60,
                   color=BLUE, edgecolor="white", linewidth=0.8, zorder=5)
        ax.scatter([xx], [float(trade["exit_price"])], marker="v", s=60,
                   color=color, edgecolor="white", linewidth=0.8, zorder=5)
        ax.plot([ex, xx], [float(trade["entry_price"]), float(trade["exit_price"])],
                color=color, linewidth=1.0, alpha=0.65)

    ax.set_title(f"{prefix.replace('_', ' · ', 1)} · trade view", loc="left",
                 fontsize=19, fontweight="bold", color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)
    tick_positions = np.linspace(0, max(len(window) - 1, 0), min(6, len(window)), dtype=int)
    if len(window):
        ax.set_xticks(tick_positions)
        ax.set_xticklabels([str(window.index[i])[:10] for i in tick_positions])
    fig.tight_layout(pad=2)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
