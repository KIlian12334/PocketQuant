"""Patch the production base image's tested backtester with sizing controls."""

from __future__ import annotations

from pathlib import Path


path = Path("/app/backtester_v5.py")
source = path.read_text(encoding="utf-8")


def replace_once(old: str, new: str) -> None:
    global source
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"Expected one production backtester match, found {count}: {old[:80]!r}")
    source = source.replace(old, new, 1)


def replace_once_after(marker: str, old: str, new: str) -> None:
    global source
    marker_index = source.find(marker)
    if marker_index < 0:
        raise RuntimeError(f"Production backtester marker not found: {marker!r}")
    before, section = source[:marker_index], source[marker_index:]
    count = section.count(old)
    if count < 1:
        raise RuntimeError(f"Production backtester match not found after marker: {old[:80]!r}")
    section = section.replace(old, new, 1)
    source = before + section


replace_once(
    "MAX_RISK_PER_TRADE = 0.02  # 2% equity risk budget per trade",
    "MAX_RISK_PER_TRADE = 0.005  # conservative 0.5% equity risk budget per trade\n"
    "MAX_POSITION_SIZE_PCT = 10.0  # cap each entry's notional at 10% of equity",
)
replace_once_after(
    "def run_backtest(",
    '    strategy = parse_strategy_payload(strategy_payload) if strategy_payload is not None else {}\n',
    '    strategy = parse_strategy_payload(strategy_payload) if strategy_payload is not None else {}\n'
    '    risk_management = strategy.get("risk_management", {}) if isinstance(strategy, dict) else {}\n'
    '    risk_per_trade_pct = float(risk_management.get("risk_per_trade_pct", MAX_RISK_PER_TRADE * 100.0))\n'
    '    max_position_size_pct = float(risk_management.get("max_position_size_pct", MAX_POSITION_SIZE_PCT))\n'
    '    if not 0 < risk_per_trade_pct <= 5:\n'
    '        raise ValueError("risk_per_trade_pct must be greater than 0 and at most 5.")\n'
    '    if not 0 < max_position_size_pct <= 100:\n'
    '        raise ValueError("max_position_size_pct must be greater than 0 and at most 100.")\n',
)
replace_once(
    "        risk_budget = max(0.0, equity * float(MAX_RISK_PER_TRADE))\n",
    "        risk_budget = max(0.0, equity * (risk_per_trade_pct / 100.0))\n",
)
replace_once(
    "        qty = risk_budget / risk_per_unit\n",
    "        qty = risk_budget / risk_per_unit\n"
    "        max_position_notional = max(0.0, equity * (max_position_size_pct / 100.0))\n"
    "        max_position_qty = max_position_notional / (entry_px * CONTRACT_MULTIPLIER)\n"
    "        qty = min(qty, max_position_qty)\n",
)
path.write_text(source, encoding="utf-8")
