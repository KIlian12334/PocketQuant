"""Prompt extension for optional portfolio and complex multi-asset strategies."""

from __future__ import annotations


PORTFOLIO_LANGUAGE_GUIDE = """

PORTFOLIO AND COMPLEX MULTI-ASSET MODE

This mode extends Advanced Features. Preserve the ordinary PocketQuant keys,
features, comparisons, classes, entry_if, pause_if, and exit_if. Add one
top-level `portfolio` object only when the request needs multiple coordinated
assets, named strategy books, order ladders, or orders depending on simulated
portfolio state.

The base keys remain required for compatibility. `direction` describes the
primary legacy strategy view, while each portfolio submission has its own
buy/long or sell/short side. `execution_price_col` selects the primary chart
market. Portfolio books may trade either direction independently.

The ordinary comparison compiler remains unchanged. `signal_if` and
`activate_if` consume its normal action clauses such as `(1)_true`,
`(2)_true_cross`, and AND groups.

PORTFOLIO SHAPE

"portfolio": {
  "markets": {
    "gold": {"price_col": "1h_GC=F_close"},
    "bitcoin": {"price_col": "1h_BTC-USD_close"}
  },
  "books": {
    "gold_support": {"market": "gold"},
    "btc_momentum": {"market": "bitcoin"}
  },
  "state_features": {},
  "order_groups": {},
  "order_rules": [],
  "constraints": {
    "max_gross_exposure_pct": 100,
    "insufficient_equity": "strict"
  }
}

Every market uses a close column. Its matching open/high/low columns are
resolved automatically. A book is a separately measured strategy sleeve tied
to one market. Multiple books may use the same market.

STATE FEATURES

State features are calculated causally inside the simulator and may depend on
positions, earlier fills, order groups, equity, or frozen calibration results:

- portfolio_equity()
- cash_available()
- gross_exposure_pct()
- net_exposure_pct()
- position_active(book=BOOK)
- position_qty(book=BOOK)
- position_weight(book=BOOK)
- average_entry_price(book=BOOK)
- unrealized_pnl(book=BOOK)
- realized_pnl(book=BOOK)
- bars_in_position(book=BOOK)
- entry_count(book=BOOK)
- book_time_exposure(book=BOOK)
- calibration_exposure(book=BOOK; basis=time)
- order_group_order_count(group=GROUP)
- order_group_pending_count(group=GROUP)
- order_group_filled_count(group=GROUP)
- order_group_fill_fraction(group=GROUP)
- order_group_notional_filled(group=GROUP)
- order_group_average_fill_price(group=GROUP)
- order_group_complete(group=GROUP)
- order_group_age(group=GROUP)
- order_group_last_fill_age(group=GROUP)
- multiply(source=(STATE); factor=NUMBER; offset=NUMBER)
- linear_transform(source=(STATE); factor=NUMBER; offset=NUMBER)
- clip(source=(STATE); minimum=NUMBER; maximum=NUMBER)
- constant(value=NUMBER)

Definitions are evaluated in written order, so later state features may use
earlier state features. State conditions use comparisons such as:
`"(gold_ladder_complete) == 1"` or
`"(gold_calibration_exposure) >= 0.30"`.

ORDER GROUPS

Price ladders freeze their zone boundaries, activation equity, prices, and
sizes when activated:

"order_groups": {
  "gold_support_ladder": {
    "book": "gold_support",
    "activate_if": ["(1)_true_cross"],
    "state_if_all": [],
    "state_if_any": [],
    "template": {
      "type": "price_ladder",
      "upper": "(1h_GC=F_support_upper)",
      "lower": "(1h_GC=F_support_lower)",
      "orders": 10,
      "spacing": "linear",
      "side": "buy",
      "size_each": {"type": "activation_equity_pct", "value": 2}
    }
  }
}

Supported ladder size types:
- activation_equity_pct
- activation_equity_fraction
- fixed_notional

ORDER RULES

"order_rules": [{
  "id": "btc_after_gold_ladder",
  "signal_if": [],
  "state_if_all": ["(gold_ladder_complete) == 1"],
  "state_if_any": [],
  "trigger": "on_true_edge",
  "submit": {
    "book": "btc_momentum",
    "action": "target_position",
    "side": "long",
    "size": {"type": "portfolio_equity_pct", "value": 10},
    "order_type": "market"
  }
}]

Supported actions:
- open
- add
- reduce
- close
- close_all
- target_position

`target_position` is idempotent: 10% means target a total 10% portfolio weight,
not buy another 10% every candle. `add` and `open` are transactions.

Supported transaction/target sizes:
- portfolio_equity_pct
- portfolio_equity_fraction
- state_equity_pct with `source`
- state_equity_fraction with `source`
- fixed_notional
- fixed_qty

Supported order types are market and limit. Limit orders require `limit_price`.
An optional `risk` object on a submission or group supports
`stop_loss_pct` and `take_profit_pct`.

Triggers:
- once
- on_true_edge
- every_bar
- every_n_bars, with repeat_every_bars

CALIBRATION

Portfolio calibration runs a shadow portfolio over the calibration rows,
freezes requested calibration exposure values, resets cash and positions, and
then runs the selected test window. `calibration_exposure(...; basis=time)`
returns a fraction from 0 to 1. For example, 30% time exposure is 0.30.

CAUSALITY

Signals and state are evaluated after a completed candle. Orders may fill only
on a later eligible bar for their own market. If the tenth gold ladder order
fills on one bar, a dependent BTC rule may observe completion at that bar's
close and fill no earlier than the next BTC bar.

Return one complete strategy JSON object and no prose.
"""


def portfolio_system_prompt(base_prompt: str) -> str:
    from feature_system_prompt import advanced_system_prompt

    advanced = advanced_system_prompt(base_prompt)
    return f"{advanced.rstrip()}\n{PORTFOLIO_LANGUAGE_GUIDE}"
