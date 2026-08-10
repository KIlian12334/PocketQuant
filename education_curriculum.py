"""Structured PocketQuant curriculum.

The curriculum has three explicit lesson roles:
- ai: using the natural-language compiler well
- code: writing and reviewing deterministic DSL
- human: research judgement, risk, and market mechanics
"""

from __future__ import annotations

from price_action_features import FEATURE_REGISTRY
from feature_system_prompt import FEATURE_LANGUAGE_GUIDE
from research_features import RESEARCH_FEATURE_REGISTRY
from research_outcomes import OUTCOME_REGISTRY


PORTFOLIO_STATE_REFERENCE = {
    "constant": (
        "constant(value=NUMBER)",
        "Creates a fixed numerical portfolio-state value.",
    ),
    "portfolio_equity": ("portfolio_equity()", "Current shared simulated portfolio equity."),
    "cash_available": ("cash_available()", "Current cash in the shared portfolio ledger."),
    "gross_exposure_pct": ("gross_exposure_pct()", "Sum of absolute book notionals as a percentage of equity."),
    "net_exposure_pct": ("net_exposure_pct()", "Signed portfolio notional as a percentage of equity."),
    "position_active": ("position_active(book=BOOK)", "Returns 1 while the named book has a position and 0 otherwise."),
    "position_qty": ("position_qty(book=BOOK)", "Signed quantity held by the named book."),
    "position_weight": ("position_weight(book=BOOK)", "Signed book notional divided by current portfolio equity."),
    "average_entry_price": ("average_entry_price(book=BOOK)", "Quantity-weighted entry price of the named book."),
    "unrealized_pnl": ("unrealized_pnl(book=BOOK)", "Open simulated P&L for the named book."),
    "realized_pnl": ("realized_pnl(book=BOOK)", "Closed simulated P&L for the named book."),
    "bars_in_position": ("bars_in_position(book=BOOK)", "Current consecutive number of bars with an active position."),
    "entry_count": ("entry_count(book=BOOK)", "Number of filled entries in the named book."),
    "book_time_exposure": ("book_time_exposure(book=BOOK)", "Fraction of elapsed simulation bars during which the book was active."),
    "calibration_exposure": (
        "calibration_exposure(book=BOOK; basis=time)",
        "Frozen fraction of shadow-calibration bars during which the book had exposure.",
    ),
    "order_group_order_count": ("order_group_order_count(group=GROUP)", "Number of child orders created by a named group."),
    "order_group_pending_count": ("order_group_pending_count(group=GROUP)", "Number of group orders that have not filled."),
    "order_group_filled_count": ("order_group_filled_count(group=GROUP)", "Number of group orders filled so far."),
    "order_group_fill_fraction": ("order_group_fill_fraction(group=GROUP)", "Filled child orders divided by total child orders."),
    "order_group_notional_filled": ("order_group_notional_filled(group=GROUP)", "Total absolute notional filled by the group."),
    "order_group_average_fill_price": ("order_group_average_fill_price(group=GROUP)", "Average fill price of completed child orders."),
    "order_group_complete": ("order_group_complete(group=GROUP)", "Returns 1 only after every child order has filled."),
    "order_group_age": ("order_group_age(group=GROUP)", "Bars elapsed since the group was activated."),
    "order_group_last_fill_age": ("order_group_last_fill_age(group=GROUP)", "Bars elapsed since the group's latest fill."),
    "multiply": (
        "multiply(source=(STATE); factor=NUMBER; offset=NUMBER)",
        "Scales a previously defined state value and optionally adds an offset.",
    ),
    "linear_transform": (
        "linear_transform(source=(STATE); factor=NUMBER; offset=NUMBER)",
        "Portfolio-state alias for multiplying a state value and adding an offset.",
    ),
    "clip": (
        "clip(source=(STATE); minimum=NUMBER; maximum=NUMBER)",
        "Restricts a previously defined state value to explicit lower and upper bounds.",
    ),
}


PORTFOLIO_STATE_DETAILS = {
    "constant": {
        "inputs": "`value` is a number or an earlier numerical state reference.",
        "example": "constant(value=0.30)",
        "output": "The supplied value on every simulated candle.",
    },
    "portfolio_equity": {
        "inputs": "No inputs.",
        "example": "portfolio_equity()",
        "output": "Current shared equity: cash plus open P&L, in portfolio currency.",
    },
    "cash_available": {
        "inputs": "No inputs.",
        "example": "cash_available()",
        "output": "Current cash in the shared simulated ledger, in portfolio currency.",
    },
    "gross_exposure_pct": {
        "inputs": "No inputs.",
        "example": "gross_exposure_pct()",
        "output": "The sum of absolute book notionals divided by equity, expressed from 0 to 100 and potentially above 100 when leverage is allowed.",
    },
    "net_exposure_pct": {
        "inputs": "No inputs.",
        "example": "net_exposure_pct()",
        "output": "Signed long notional minus short notional, divided by equity and expressed as a percentage.",
    },
    "position_active": {
        "inputs": "`book` must be a name declared in `portfolio.books`.",
        "example": "position_active(book=gold_support)",
        "output": "1 while that book has non-zero quantity; otherwise 0.",
    },
    "position_qty": {
        "inputs": "`book` must be a name declared in `portfolio.books`.",
        "example": "position_qty(book=gold_support)",
        "output": "Signed instrument quantity: positive for long, negative for short, and 0 when flat.",
    },
    "position_weight": {
        "inputs": "`book` must be a name declared in `portfolio.books`.",
        "example": "position_weight(book=btc_momentum)",
        "output": "Signed marked book notional divided by current shared equity. A 20% long weight is 0.20.",
    },
    "average_entry_price": {
        "inputs": "`book` must be a name declared in `portfolio.books`.",
        "example": "average_entry_price(book=gold_support)",
        "output": "Quantity-weighted average price of the book's currently open lots; NaN while flat.",
    },
    "unrealized_pnl": {
        "inputs": "`book` must be a name declared in `portfolio.books`.",
        "example": "unrealized_pnl(book=gold_support)",
        "output": "Marked but not yet closed P&L for the book, in portfolio currency.",
    },
    "realized_pnl": {
        "inputs": "`book` must be a name declared in `portfolio.books`.",
        "example": "realized_pnl(book=gold_support)",
        "output": "Cumulative closed P&L and entry fees recorded for the named book.",
    },
    "bars_in_position": {
        "inputs": "`book` must be a name declared in `portfolio.books`.",
        "example": "bars_in_position(book=btc_momentum)",
        "output": "Consecutive simulated bars with an active position, resetting to 0 when the book becomes flat.",
    },
    "entry_count": {
        "inputs": "`book` must be a name declared in `portfolio.books`.",
        "example": "entry_count(book=gold_support)",
        "output": "Cumulative number of filled entries or additions in that book.",
    },
    "book_time_exposure": {
        "inputs": "`book` must be a name declared in `portfolio.books`.",
        "example": "book_time_exposure(book=gold_support)",
        "output": "Active bars divided by elapsed simulation bars, returned as a fraction from 0 to 1.",
    },
    "calibration_exposure": {
        "inputs": (
            "`book` must be declared in `portfolio.books`; `basis` currently accepts "
            "only `time`. Calibration must be enabled for a measured value."
        ),
        "example": "calibration_exposure(book=gold_support; basis=time)",
        "output": "The frozen fraction of shadow-calibration bars during which the book was active; 30% is 0.30.",
    },
    "order_group_order_count": {
        "inputs": "`group` must be a name declared in `portfolio.order_groups`.",
        "example": "order_group_order_count(group=gold_support_ladder)",
        "output": "Number of child orders created by the group; 0 before activation.",
    },
    "order_group_pending_count": {
        "inputs": "`group` must be a name declared in `portfolio.order_groups`.",
        "example": "order_group_pending_count(group=gold_support_ladder)",
        "output": "Created child orders that have not filled yet.",
    },
    "order_group_filled_count": {
        "inputs": "`group` must be a name declared in `portfolio.order_groups`.",
        "example": "order_group_filled_count(group=gold_support_ladder)",
        "output": "Number of child orders that have filled so far.",
    },
    "order_group_fill_fraction": {
        "inputs": "`group` must be a name declared in `portfolio.order_groups`.",
        "example": "order_group_fill_fraction(group=gold_support_ladder)",
        "output": "Filled count divided by created count, from 0 to 1.",
    },
    "order_group_notional_filled": {
        "inputs": "`group` must be a name declared in `portfolio.order_groups`.",
        "example": "order_group_notional_filled(group=gold_support_ladder)",
        "output": "Total absolute notional filled across the group's child orders.",
    },
    "order_group_average_fill_price": {
        "inputs": "`group` must be a name declared in `portfolio.order_groups`.",
        "example": "order_group_average_fill_price(group=gold_support_ladder)",
        "output": "Arithmetic mean of the group's completed fill prices; NaN before its first fill.",
    },
    "order_group_complete": {
        "inputs": "`group` must be a name declared in `portfolio.order_groups`.",
        "example": "order_group_complete(group=gold_support_ladder)",
        "output": "1 after every created child order has filled; otherwise 0.",
    },
    "order_group_age": {
        "inputs": "`group` must be a name declared in `portfolio.order_groups`.",
        "example": "order_group_age(group=gold_support_ladder)",
        "output": "Bars since activation; NaN before the group has activated.",
    },
    "order_group_last_fill_age": {
        "inputs": "`group` must be a name declared in `portfolio.order_groups`.",
        "example": "order_group_last_fill_age(group=gold_support_ladder)",
        "output": "Bars since the most recent child fill; NaN before the first fill.",
    },
    "multiply": {
        "inputs": (
            "`source` is an earlier state feature or numerical market column; "
            "`factor` scales it and optional `offset` defaults to 0."
        ),
        "example": "multiply(source=(gold_calibration_exposure); factor=1.5; offset=0)",
        "output": "`source × factor + offset` on each simulated candle.",
    },
    "linear_transform": {
        "inputs": (
            "`source` is an earlier state feature or numerical market column; "
            "`factor`—or its alias `multiplier`—scales it, and `offset` defaults to 0."
        ),
        "example": "linear_transform(source=(gold_weight); factor=0.5; offset=0.10)",
        "output": "`source × factor + offset`. This is the portfolio-runtime form, not the ordinary feature-layer function.",
    },
    "clip": {
        "inputs": (
            "`source` is an earlier state feature or numerical market column. "
            "`minimum` and `maximum` are bounds; aliases `min` and `max` are also accepted."
        ),
        "example": "clip(source=(raw_btc_target); minimum=0; maximum=0.80)",
        "output": "The source value, limited so it cannot fall below the minimum or exceed the maximum.",
    },
}

_MISSING_PORTFOLIO_STATE_DETAILS = (
    set(PORTFOLIO_STATE_REFERENCE) - set(PORTFOLIO_STATE_DETAILS)
)
if _MISSING_PORTFOLIO_STATE_DETAILS:
    raise RuntimeError(
        "Education curriculum is missing portfolio-state details: "
        + ", ".join(sorted(_MISSING_PORTFOLIO_STATE_DETAILS))
    )


STANDARD_INDICATOR_REFERENCE = {
    "sma": ("sma-lookback", "Simple moving average of the last `lookback` completed values."),
    "ema": ("ema-lookback", "Exponentially weighted moving average; recent values receive more weight."),
    "rsi": ("rsi-lookback", "Relative Strength Index on a 0–100 scale."),
    "bollingerupper": ("bollingerupper-lookback", "Upper Bollinger boundary: rolling mean plus two standard deviations."),
    "bollingermid": ("bollingermid-lookback", "Middle Bollinger boundary: the rolling mean."),
    "bollingerlower": ("bollingerlower-lookback", "Lower Bollinger boundary: rolling mean minus two standard deviations."),
    "bollingerwidth": ("bollingerwidth-lookback", "Distance between the upper and lower Bollinger boundaries."),
    "macdline": ("macdline", "MACD line calculated from the system's fast and slow exponential averages."),
    "macdsignal": ("macdsignal", "Smoothed signal line of the MACD line."),
    "macdhist": ("macdhist", "Difference between the MACD line and its signal line."),
}


FEATURE_EDUCATION_DETAILS = {
    "formula": {
        "description": (
            "Calculates safe arithmetic between numerical rows independently on "
            "each candle. LiteScript creates this feature automatically when an "
            "expression such as an ETH/BTC price ratio feeds another feature."
        ),
        "inputs": (
            "`expression` contains existing numerical columns, constants, "
            "parentheses, and only `+`, `-`, `*`, or `/`. Arbitrary Python and "
            "function execution are not allowed."
        ),
        "example": (
            'formula(expression="[(1h_ETH-USD_close) / (1h_BTC-USD_close)]")'
        ),
        "output": (
            "One numerical value per candle. Division by zero or a missing "
            "input produces no value rather than infinity."
        ),
    },
    "linear_transform": {
        "description": (
            "Transforms another numerical column independently on every candle: "
            "output = source * multiplier + offset, followed by optional minimum "
            "and maximum bounds."
        ),
        "inputs": (
            "`source` is a numerical column; `multiplier` defaults to 1; `offset` "
            "defaults to 0; optional `minimum` and `maximum` clamp the result."
        ),
        "example": (
            'linear_transform(source=(1h_BTC-USD_trend_length); multiplier=1; '
            'offset=0; minimum=30; maximum=100)'
        ),
        "output": "One numerical value per candle, suitable as a dynamic comparison threshold.",
    },
    "observation_statistic": {
        "description": (
            "Combines the latest completed observations rather than the latest "
            "candles. Blank candles are skipped, so every finished uptrend or "
            "other measured period contributes one value."
        ),
        "inputs": (
            "`source` is normally the sparse `completed` output of `event_count`. "
            "`statistic` selects mean, median, min, max, standard deviation, or "
            "percentile. `observations` is the number of completed values to use, "
            "not a candle lookback. `minimum_observations` controls when the result "
            "first becomes available. Optional rounding creates a whole-number "
            "quota; optional bounds are applied only when explicitly requested."
        ),
        "example": (
            "observation_statistic(source=(1h_GC=F_higher_lows_per_uptrend); "
            "statistic=mean; observations=10; minimum_observations=3; "
            "rounding=nearest; output=value)"
        ),
        "output": (
            "`value` holds the latest statistic, `count` reports available observations, "
            "and sparse `update` emits only when a new source observation updates it."
        ),
    },
    "rolling_volatility": {
        "description": (
            "Calculates the rolling standard deviation of percentage returns using "
            "only information available up to each candle."
        ),
        "inputs": "`source` is normally a close-price column; `lookback` is the number of completed observations in the rolling sample.",
        "example": "rolling_volatility(source=(1h_BTC-USD_close); lookback=30)",
        "output": "A numerical volatility percentage for every sufficiently warmed-up candle.",
    },
    "rolling_percentile": {
        "description": (
            "Ranks the current numerical value against its preceding values inside "
            "a causal rolling window, returning a value from 0 to 100."
        ),
        "inputs": "`source` is any numerical column; `lookback` sets the historical ranking window.",
        "example": "rolling_percentile(source=(1h_BTC-USD_realized_volatility); lookback=500)",
        "output": "0 means unusually low relative to the window; 100 means unusually high.",
    },
    "structure_state": {
        "description": (
            "Turns confirmed pivot highs and lows into a current market-structure "
            "number: 0 unresolved, 1 higher-high/higher-low, 2 lower-high/lower-low, "
            "3 expanding, and 4 contracting. An `event_pulse` can watch this number "
            "to mark when a state starts or ends."
        ),
        "inputs": "`pivot_highs` and `pivot_lows` must be sparse numerical columns created by causal pivot functions.",
        "example": "structure_state(pivot_highs=(1h_GC=F_pivot_highs); pivot_lows=(1h_GC=F_pivot_lows))",
        "output": "A numerical state code on every candle after enough confirmed pivots exist.",
    },
    "structure_run_length": {
        "description": (
            "Counts consecutive candles for which a numerical structure state "
            "equals the requested state, resetting to zero when it stops matching."
        ),
        "inputs": "`structure_state` is a numerical state column; `target_state` is the state code to count, such as 1 for an HH/HL structure.",
        "example": "structure_run_length(structure_state=(1h_BTC-USD_structure_state); target_state=1)",
        "output": "A candle-by-candle duration column that can drive later dynamic features.",
    },
    "event_pulse": {
        "description": (
            "Watches an existing numerical column and marks the one candle on which "
            "something happens. It is how a lasting state becomes a separate start "
            "or end column: 1 on the transition candle and NaN elsewhere."
        ),
        "inputs": (
            "`source` must already exist from OHLCV, an indicator, or an earlier "
            "feature; comparisons are calculated later and cannot supply it. "
            "`mode=enter_state` marks the change into `value`, while "
            "`mode=exit_state` marks the change away from it. Other modes mark a "
            "finite or positive observation, equality/rising edge, cross, first "
            "finite value, or change. Cross modes also require `reference`. Save "
            "separate calls under names such as `uptrend_start` and `uptrend_end`."
        ),
        "example": (
            "event_pulse(source=(1h_GC=F_structure_state); "
            "mode=enter_state; value=1)"
        ),
        "output": (
            "A sparse column containing 1.0 only on matching event candles. A state "
            "that remains active for 80 candles still produces one start pulse. "
            "Create a second call with `mode=exit_state` for its end pulse."
        ),
    },
    "event_count": {
        "description": (
            "Reads event, start, and end columns that were created earlier. The start "
            "opens a tally sheet, each event adds one mark, and the end closes it. "
            "The function does not decide what an uptrend is or create its boundaries."
        ),
        "inputs": (
            "`event` is the previously created pulse that receives tally marks. "
            "`start_event` and `end_event` are previously created boundary pulses, "
            "often made by two `event_pulse` calls watching one state column. For "
            "intervals between repeated events, provide one `boundary_event` instead. "
            "Optional `maximum_duration` expires an unfinished sheet; without it, "
            "duration is unlimited. Start and end candles are excluded by default."
        ),
        "example": (
            "event_count(event=(1h_GC=F_higher_low_event); "
            "start_event=(1h_GC=F_uptrend_start); "
            "end_event=(1h_GC=F_uptrend_end); "
            "output=completed)"
        ),
        "output": (
            "`completed` is sparse on valid end candles; `held` retains the latest "
            "completed total; `running`, `active`, and `duration` describe the open episode."
        ),
    },
    "event_window_extreme": {
        "description": (
            "Records a minimum or maximum strictly after a causal start event and "
            "before a causal end event, then freezes it for later candles."
        ),
        "inputs": (
            "`source` is the measured column; `start_event` and `end_event` are "
            "numerical event columns; `operation` is `min` or `max`; "
            "`maximum_duration` sets the deadline; `event_value` defaults to 1 "
            "so it composes directly with `event_pulse`."
        ),
        "example": (
            "event_window_extreme(source=(1h_BTC-USD_low); "
            "start_event=(1h_BTC-USD_break_age); end_event=(1h_BTC-USD_retouch_age); "
            "operation=min; maximum_duration=20; event_value=1)"
        ),
        "output": "NaN until a valid end event, then the frozen event-bounded extreme.",
    },
    "event_projection": {
        "description": (
            "Freezes a numerical value and slope when an event occurs, then projects "
            "that exact line forward without allowing later observations to refit it."
        ),
        "inputs": (
            "`value` is the line price on the event candle; `slope` is its price change "
            "per candle; `event` identifies the anchor candle; `event_value` defaults "
            "to 0; `maximum_duration` limits the projection."
        ),
        "example": (
            "event_projection(value=(1h_BTC-USD_fitted_line); "
            "slope=(1h_BTC-USD_fitted_slope); event=(1h_BTC-USD_break_age); "
            "event_value=0; maximum_duration=100)"
        ),
        "output": "The frozen event value plus frozen slope multiplied by elapsed candles.",
    },
}


def _feature_signature(function_name: str) -> str:
    signature_section = FEATURE_LANGUAGE_GUIDE.split("Compact signatures", 1)[-1].split(
        "Registered feature functions:", 1
    )[0]
    for raw_line in signature_section.splitlines():
        line = raw_line.strip()
        if not line.startswith("- "):
            continue
        head = line.split("(", 1)[0]
        if function_name in head:
            return line[2:]
        if head == "- rolling_min/max/mean/std/mad" and function_name in {
            "rolling_min", "rolling_max", "rolling_mean", "rolling_std", "rolling_mad"
        }:
            return line[2:]
    return f"{function_name}(named arguments)"


REFERENCE_ENTRIES = [
    {
        "name": name,
        "kind": "Indicator",
        "signature": f"(interval_asset_{field})",
        "description": description,
        "usage": (
            f"Example: `(1h_BTC-USD_{field})`. Put the numerical lookback after "
            "the final hyphen where shown. Use this column in comparison operands, "
            "arithmetic, history expressions, or feature inputs."
        ),
    }
    for name, (field, description) in STANDARD_INDICATOR_REFERENCE.items()
] + [
    {
        "name": name,
        "kind": "Advanced feature",
        "signature": _feature_signature(name),
        "description": FEATURE_EDUCATION_DETAILS.get(name, {}).get(
            "description", registered.description
        ),
        "usage": (
            (
                f"**Inputs:** {FEATURE_EDUCATION_DETAILS[name]['inputs']}\n\n"
                f"**Example:** `{FEATURE_EDUCATION_DETAILS[name]['example']}`\n\n"
                f"**Output:** {FEATURE_EDUCATION_DETAILS[name]['output']}"
            ) if name in FEATURE_EDUCATION_DETAILS else (
                "Create a uniquely named column in `features`. Replace column inputs "
                "with `(interval_asset_column)`, supply numerical parameters directly, "
                "and use one of the displayed `|` choices for text parameters. Parameters "
                "marked optional may be omitted. The result is a numerical column that "
                "can be referenced in `comparisons` or by a later feature."
            )
        ),
    }
    for name, registered in sorted(FEATURE_REGISTRY.items())
]

REFERENCE_ENTRIES.extend(
    {
        "name": name,
        "kind": "Portfolio state",
        "signature": signature,
        "description": description,
        "usage": (
            f"**Inputs:** {PORTFOLIO_STATE_DETAILS[name]['inputs']}\n\n"
            f"**Example:** `{PORTFOLIO_STATE_DETAILS[name]['example']}`\n\n"
            f"**Output:** {PORTFOLIO_STATE_DETAILS[name]['output']}\n\n"
            "Use this call inside `portfolio.state_features`. State definitions run "
            "in written order, so a later definition may reference an earlier one. "
            "Use the named result in `state_if_all`, `state_if_any`, or a state-based "
            "order size."
        ),
    }
    for name, (signature, description) in sorted(PORTFOLIO_STATE_REFERENCE.items())
)


RESEARCH_FEATURE_SIGNATURES = {
    "return": "return(source; periods=1; method=simple|log)",
    "log_return": "log_return(source; periods=1)",
    "rolling_correlation": "rolling_correlation(source_a; source_b; lookback; method=pearson|spearman)",
    "rolling_covariance": "rolling_covariance(source_a; source_b; lookback)",
    "rolling_beta": "rolling_beta(target; benchmark; lookback)",
    "rolling_regression": "rolling_regression(target; predictor; lookback; output=residual|beta|alpha|r2)",
    "relative_strength": "relative_strength(source; benchmark; lookback; output=ratio|change|zscore)",
    "spread": "spread(source_a; source_b; hedge_ratio=1; intercept=0)",
    "rolling_drawdown": "rolling_drawdown(source; lookback; output=fraction|percent)",
    "drawdown_duration": "drawdown_duration(source; lookback)",
    "rolling_quantile": "rolling_quantile(source; lookback; quantile=0.5)",
    "rolling_rank": "rolling_rank(source; lookback)",
    "rolling_skew": "rolling_skew(source; lookback)",
    "rolling_kurtosis": "rolling_kurtosis(source; lookback)",
    "rolling_autocorrelation": "rolling_autocorrelation(source; lookback; lag=1)",
    "downside_volatility": "downside_volatility(source; lookback; threshold=0)",
    "rolling_sum_research": "rolling_sum_research(source; lookback)",
    "rolling_count": "rolling_count(source; lookback; mode=positive|negative|finite|equals; value=0)",
}

RESEARCH_OUTCOME_SIGNATURES = {
    "forward_return": "forward_return(source; bars; method=simple|log)",
    "forward_change": "forward_change(source; bars)",
    "forward_volatility": "forward_volatility(source; bars)",
    "forward_extreme": "forward_extreme(source; bars; output=max_return|min_return|max_value|min_value|range)",
    "forward_drawdown": "forward_drawdown(source; bars)",
    "forward_path_efficiency": "forward_path_efficiency(source; bars)",
    "event_occurs_within": "event_occurs_within(event; bars)",
    "event_count_forward": "event_count_forward(event; bars)",
    "time_to_event": "time_to_event(event; maximum_bars)",
    "time_to_threshold": (
        "time_to_threshold(source; threshold; direction=down|up; "
        "reference=anchor|running_peak|running_trough; "
        "unit=fraction|percent|price; maximum_bars)"
    ),
    "time_to_drawdown": (
        "time_to_drawdown(source; threshold=0.05; "
        "unit=fraction|percent; maximum_bars)"
    ),
    "return_to_event": "return_to_event(source; event; maximum_bars; method=simple|log)",
    "event_count_to_event": "event_count_to_event(event; end_event; maximum_bars; include_anchor=false; include_end=false)",
    "forward_correlation": "forward_correlation(source_a; source_b; bars; method=returns|levels)",
}

REFERENCE_ENTRIES.extend(
    {
        "name": name,
        "kind": "Research feature",
        "signature": RESEARCH_FEATURE_SIGNATURES[name],
        "description": registered.description,
        "usage": (
            "Use this causal function inside the Research DSL `features` object. "
            "It may use only information already available at that timestamp. The "
            "result can define comparisons and named events, but it is not added to "
            "the strategy DSL."
        ),
    }
    for name, registered in sorted(RESEARCH_FEATURE_REGISTRY.items())
    if name in RESEARCH_FEATURE_SIGNATURES
)

REFERENCE_ENTRIES.extend(
    {
        "name": name,
        "kind": "Research outcome",
        "signature": RESEARCH_OUTCOME_SIGNATURES[name],
        "description": registered.description,
        "usage": (
            "Use this function only inside `studies[].outcomes` in Research DSL. "
            "It measures what happened after an already fixed event. Outcome columns "
            "are structurally unavailable to comparisons, events, and trading strategies."
        ),
    }
    for name, registered in sorted(OUTCOME_REGISTRY.items())
)


def _chapter(
    chapter_id,
    role,
    section,
    title,
    minutes,
    lesson,
    takeaway,
    question,
    choices,
    answer,
    explanation,
    path=None,
):
    return {
        "id": chapter_id,
        "role": role,
        "section": section,
        "track": {"ai": "AI workflow", "code": "DSL", "human": "Research practice"}[role],
        "title": title,
        "minutes": minutes,
        "lesson": lesson.strip(),
        "takeaway": takeaway,
        "question": question,
        "choices": choices,
        "answer": answer,
        "explanation": explanation,
        "path": path,
    }


CORE_CHAPTERS = [
    _chapter(
        "ai_one_minute",
        "ai",
        "Start here",
        "Your first strategy in one minute",
        2,
        """
You are not here to study syntax before testing your first idea. Open
**Natural Language**, leave **Normal** selected, and explain the idea
as you would to another person.

For your first software demonstration, copy this deliberately simple rule set:

> Using historical BTC-USD 1-hour candles, run an educational simulation. Model
> a hypothetical long position opening when RSI 14 crosses below 30 and closing
> when RSI crosses above 50. Apply a simulated 3% stop boundary. These arbitrary
> thresholds are only for learning the software; do not treat them as a trading
> recommendation.

Press **Send**. PocketQuant translates the sentence, validates the rules, loads
the data, and runs the backtest. That is enough for a first experiment.

You may be surprised by a few things. Results can vary because the prompt leaves
some simulation rules open—for example, it does not specify a take-profit boundary. The AI
tries to make reasonable assumptions when details are missing. Most importantly,
many generated strategies will be unsuccessful in the historical simulation.
Past performance does not guarantee future results.

Now copy the provided DSL code below, paste it into the **DSL Coding** editor,
and run the backtest. With the same data and settings, it will produce the same
simulated historical result every time.

PocketQuant never asks an AI to perform the backtest. The AI translates your
idea into explicit DSL. Our deterministic, proprietary engine then compiles
those rules into optimized code and can simulate more than 20,000 candles per
second. This is the important difference: natural language makes strategy
creation fast, while the visible DSL makes the resulting experiment repeatable
and auditable.
""",
        "One clear sentence is enough to run a first market simulation.",
        "Which prompt is most likely to compile into an auditable strategy?",
        [
            "Make a powerful Bitcoin strategy.",
            "Educational BTC-USD 1h simulation; explicit EMA/RSI rules and modeled boundaries.",
            "Find something that never loses.",
        ],
        1,
        "It identifies the market, timeframe, direction, logic and risk.",
        "nl_1m",
    ),
    _chapter(
        "ai_prompt_contract",
        "ai",
        "Natural-language workflow",
        "Prompt observations, not outcomes",
        5,
        """
Ask the model to translate a testable observation. Do not ask it to recommend a
trade or manufacture profit.

Good prompt components:

- Observable inputs: price, volume, indicator, feature or another market.
- Numerical parameters: lookbacks, thresholds and time windows.
- Event ordering: what must happen first and how quickly the next event follows.
- Action: entry, pause or exit.
- Risk: only the controls you deliberately want tested.

Replace `simulate buying on strong momentum` with `simulate an entry when 20-bar
slope is above 0.08 ATR per bar and movement efficiency is at least 0.35`.
Replace `near support` with a
numerical distance from a named level.
""",
        "The AI should compile your definitions, not silently invent them.",
        "What should the model do with the phrase “turns upward sharply”?",
        [
            "Leave it subjective.",
            "Translate it into an explicit slope, acceleration or recovery threshold.",
            "Assume it means one green candle.",
        ],
        1,
        "Subjective chart language becomes testable only after numerical definition.",
    ),
    _chapter(
        "ai_standard_advanced",
        "ai",
        "Natural-language workflow",
        "Choose the right capability level",
        4,
        """
Use **Normal** for OHLCV, SMA, EMA, RSI, Bollinger values, MACD, historical
reducers and ordinary comparisons. It uses the smaller prompt and is usually
cheaper and faster.

Use **Advanced functions** when the request needs named calculated columns such
as causal pivots, fitted lines, channels, structural levels, gap state,
normalized movement or curve measurements.

Advanced mode does not replace comparisons. It creates numbers; comparisons
still decide what is true.

Use **Advanced functions + portfolios and complex multi-asset strategies** only
when simulated orders must coordinate named books or markets—for example, a BTC
order that becomes eligible after a gold ladder finishes filling. It adds a
portfolio execution layer after the unchanged feature and comparison compiler.
""",
        "Choose the smallest language capable of expressing the observation.",
        "Which request requires Advanced mode?",
        [
            "RSI 14 crosses above 30.",
            "Fit a robust line through confirmed higher lows.",
            "Close is above EMA 50.",
        ],
        1,
        "Confirmed geometry needs Advanced functions; cross-book orders need Portfolio mode.",
    ),
    _chapter(
        "ai_debug",
        "ai",
        "Natural-language workflow",
        "Repair a failed generation",
        5,
        """
Read the failure category before changing the strategy:

- **Asset or market data:** verify the provider ticker and interval.
- **JSON syntax:** repair punctuation or an incomplete object.
- **DSL field syntax:** verify `(interval_asset_field)` and indicator lookbacks.
- **Missing feature:** enable Advanced mode or replace the unsupported name.
- **No trades:** inspect entry, pause and exit signal counts.

Ask for one correction at a time. Include the technical error and preserve the
original observation. A successful retry should explain the failure through
changed DSL, not merely generate unrelated logic.
""",
        "Debug the failing layer instead of randomly weakening conditions.",
        "A strategy has entry signals but every one is paused. What should you inspect?",
        ["The chart colors", "`pause_if` and its classes", "The strategy name"],
        1,
        "The diagnostics already identify the layer blocking execution.",
    ),
    _chapter(
        "dsl_twenty_minutes",
        "code",
        "Start here",
        "Your first DSL strategy in twenty minutes",
        8,
        """
Let us build one small, hypothetical rule: **simulate opening a position when
RSI is below a threshold and closing it after RSI recovers**. The numbers are
arbitrary teaching values, not a recommendation. You do not need to understand
the whole DSL before starting.

### Step 1 — Define the idea

- Market: Bitcoin/USD
- Candles: one hour
- Direction: long
- Entry: RSI 14 crosses below 30
- Exit: RSI 14 crosses above 50

That is already a complete idea. The next steps only translate it.

### Step 2 — Name the strategy and traded price

```json
"strategy_id": "my_first_rsi_strategy",
"direction": "long",
"execution_price_col": "1h_BTC-USD_close"
```

### Step 3 — Describe the entry

```json
{"id": 1, "class": "1",
 "field_a": "(1h_BTC-USD_rsi-14)",
 "operator": "<", "field_b": 30, "cross": true}
```

Read it from left to right: RSI 14 crosses below 30. `cross: true` makes this a
one-time event instead of a condition that repeats on every oversold candle.

### Step 4 — Describe the exit

```json
{"id": 2, "class": "2",
 "field_a": "(1h_BTC-USD_rsi-14)",
 "operator": ">", "field_b": 50, "cross": true}
```

### Step 5 — Connect those facts to actions

```json
"entry_if": ["(1)_true"],
"pause_if": [],
"exit_if": ["(2)_true"]
```

Now put the two comparison objects in the `comparisons` list:

```json
{
  "strategy_id": "my_first_rsi_strategy",
  "direction": "long",
  "execution_price_col": "1h_BTC-USD_close",
  "comparisons": [
    {"id": 1, "class": "1", "field_a": "(1h_BTC-USD_rsi-14)",
     "operator": "<", "field_b": 30, "cross": true},
    {"id": 2, "class": "2", "field_a": "(1h_BTC-USD_rsi-14)",
     "operator": ">", "field_b": 50, "cross": true}
  ],
  "entry_if": ["(1)_true"],
  "pause_if": [],
  "exit_if": ["(2)_true"]
}
```

Paste this into **DSL Coding** and run it. Then make one tiny change: replace 30
with 25 and run it again. You have now written and modified a strategy without
the AI. Stops, sizing, history, and advanced features can wait.
""",
        "Build one readable RSI strategy in small pieces before learning the larger language.",
        "What is the first useful modification?",
        [
            "Add twenty indicators.",
            "Change one field or threshold and observe the effect.",
            "Remove the exit.",
        ],
        1,
        "One controlled change preserves interpretability.",
        "dsl_20m",
    ),
    _chapter(
        "dsl_contract",
        "code",
        "DSL foundations",
        "The strategy JSON contract",
        6,
        """
Core keys are `strategy_id`, `direction`, `execution_price_col`, `comparisons`,
`entry_if`, `pause_if`, and `exit_if`. Optional keys are `features`,
`risk_management`, and `active_conditions`.

Fields use `(interval_asset_column)`: `(1d_GC=F_close)`,
`(15m_BTC-USD_volume)`, `(1h_AAPL_rsi-14)`.

Canonical aliases include `GC=F` for gold, `BTC-USD` for Bitcoin/USD and
`ETH-USD` for Ethereum/USD. A strategy may observe several markets while
`execution_price_col` explicitly selects the traded market.
""",
        "The strategy contract identifies data, facts, actions and execution separately.",
        "Which field is valid daily gold RSI?",
        ["(GC=F_1d_rsi)", "(1d_GC=F_rsi-14)", "(1d_rsi_GC=F-14)"],
        1,
        "Fields are ordered interval, asset, then measurement.",
        "dsl_20m",
    ),
    _chapter(
        "dsl_expressions",
        "code",
        "DSL foundations",
        "Numbers, expressions and history",
        8,
        """
Comparisons accept numerical constants, columns and arithmetic expressions.
Historical syntax is `_n-z-ago`. A range must reduce to one number with
`.mean`, `.max`, `.min`, `.std`, `.change`, `.pct_change`, or `.max%-N`.

Examples:

- `(1h_BTC-USD_close)_2-2-ago`
- `(1h_BTC-USD_high)_1-20-ago.max`
- `[(1h_BTC-USD_ema-20) - (1h_BTC-USD_ema-50)].abs`
- `(1h_BTC-USD_close)_all.max%-5`

`_all` and rolling ranges use past observations. Negative shifts are forbidden.
""",
        "Every comparison operand must resolve to one number at each timestamp.",
        "Which is a valid previous-20-bar high?",
        [
            "(1h_BTC-USD_high)_1-20-ago.max",
            "(1h_BTC-USD_high)_1-20-ago",
            "(1h_BTC-USD_high)_-20.max",
        ],
        0,
        "A historical range requires a reducer.",
        "dsl_20m",
    ),
    _chapter(
        "dsl_comparisons",
        "code",
        "DSL foundations",
        "Comparisons and classes",
        7,
        """
A comparison converts two numbers into a Boolean series. It contains `id`,
`class`, `field_a`, `operator`, `field_b`, and `cross`.

Classes bundle facts for action logic. Class numbers are not comparison IDs.
Every class referenced by an action must exist. `cross: true` preserves only a
false-to-true transition; persistent conditions normally use `cross: false`.

Prefer numerical feature outputs such as trendline price, distance and fit score.
Create separate comparisons for acceptable ranges and quality requirements.
""",
        "Features create measurements; comparisons turn measurements into facts.",
        "What does `cross: true` do?",
        [
            "Uses future data.",
            "Keeps the first false-to-true transition.",
            "Makes the condition true forever.",
        ],
        1,
        "Cross converts a persistent state into a discrete event.",
        "dsl_20m",
    ),
    _chapter(
        "dsl_actions",
        "code",
        "DSL foundations",
        "Simulated entry, pause, exit and Boolean time",
        8,
        """
Separate outer action items are OR alternatives. A nested list is an AND group:

`[["(1)_true", "(2)_true"], ["(3)_true"]]` means `(1 AND 2) OR 3`.

History clauses include `(2)_true_1-5-ago_min-2`, `max-N`, and `exact-N`.
`_cross` applies transition logic to an action group. `_switch` requires the
referenced classes to reset before another signal.

Execution priority is exit, pause, entry. Signals based on a completed bar fill
at a later available execution price.
""",
        "Action clauses combine Boolean facts across alternatives, conjunctions and time.",
        "Which structure means classes 1 and 2 must both be true?",
        ['["(1)_true", "(2)_true"]', '[["(1)_true", "(2)_true"]]', '"(1,2)_false"'],
        1,
        "One nested group is an AND requirement.",
        "dsl_20m",
    ),
    _chapter(
        "dsl_features",
        "code",
        "Feature language",
        "Named feature columns",
        7,
        """
`features` maps a new column name to a function-expression string:

```json
"features": {
  "1h_BTC-USD_atr_custom":
    "atr(high=(1h_BTC-USD_high); low=(1h_BTC-USD_low); close=(1h_BTC-USD_close); lookback=14)"
}
```

Arguments are separated by semicolons. Inputs in parentheses reference OHLCV,
ordinary indicators or earlier named features. The result becomes a normal
dataframe column usable by comparisons.

Use `output=price`, `slope`, `fit_score`, `age`, `state`, `upper` or `lower`
when a calculation has several numerical outputs. Unavailable structural prices
are `NaN`, never an invented zero.
""",
        "A feature function adds a named numerical column without changing action logic.",
        "How should a missing trendline price be represented?",
        ["Zero", "The latest close", "NaN"],
        2,
        "Zero is a real number and could create false comparisons.",
    ),
    _chapter(
        "dsl_dependencies",
        "code",
        "Feature language",
        "Feature dependency order",
        6,
        """
The compiler derives calculation levels automatically:

`OHLCV → ATR and pivots → higher lows → trendline → normalized distance`.

Users name columns; they do not label A, B, C or D manually. Every referenced
feature must exist, dependencies must be acyclic, and a feature may not overwrite
OHLCV or an existing indicator.

Ordinary indicators referenced inside feature expressions are parsed and
calculated first. Independent features in the same level can be computed without
changing the meaning of later comparisons.
""",
        "Feature order follows dependencies, not JSON display order.",
        "What happens when feature A depends on B and B depends on A?",
        ["They alternate", "The compiler rejects the cycle", "Both become zero"],
        1,
        "A circular calculation has no valid first value.",
    ),
    _chapter(
        "dsl_runtime",
        "code",
        "Positions and risk",
        "Risk management and runtime state",
        8,
        """
`risk_management` supports fixed stops and targets, trailing profit,
maximum drawdown and daily/weekly/monthly loss limits.

`active_conditions` operates after a position exists. Runtime fields include
`rt_equity`, `rt_cash`, `rt_used_margin`, `rt_free_margin`, `rt_open_trades`,
`rt_open_pnl`, `rt_avg_entry_price`, `rt_bars_since_setup_entry`, and
`rt_setup_active`.

Optional top-level `max_trades_per_setup` is a positive integer cap for
strategies that deliberately impose a count limit during one setup. If omitted,
the engine has no maximum open-trade count and no per-setup count ceiling.
Available equity, required margin, sizing and risk controls can still produce
fewer fills than the strategy signals.

Use ordinary comparisons for market setup logic. Use runtime conditions only for
position-dependent additions or exits. Neither layer can override enforced risk
limits.
""",
        "Market features describe the setup; runtime fields describe the open position.",
        "Which value measures capital remaining after used margin?",
        ["rt_free_margin", "rt_open_trades", "rt_bars_since_setup_entry"],
        0,
        "`rt_free_margin` is equity less used margin.",
    ),
    _chapter(
        "human_determinism",
        "human",
        "Research discipline",
        "Write the rule before seeing the result",
        6,
        """
Determinism means identical inputs produce identical actions. Replace `looks
strong` with observable variables, thresholds, event order and execution timing.

Write the hypothesis, data, timeframe, costs, parameters and rejection criterion
before inspecting performance. Changing those definitions after seeing results
creates a different experiment and must be recorded as such.
""",
        "Discipline is an executable specification and an honest audit trail.",
        "Which rule is auditable?",
        [
            "Simulate an entry when momentum feels convincing.",
            "Simulate an entry on the bar after RSI crosses above 30.",
            "Simulate an entry when the market looks safe.",
        ],
        1,
        "The event and timing are defined before the outcome.",
    ),
    _chapter(
        "human_lookahead",
        "human",
        "Research discipline",
        "Information first, simulated action second, fill model third",
        7,
        """
A completed candle is known only when it closes. A simulated action using that
close cannot assume a fill at the same close. Confirmed pivots are known only after
their configured `right_bars` have completed.

This is the timing rule inside one simulation: a value may be used only after it
could have been known. The later **Avoiding overfitting** section applies the same
principle to data preparation, strategy selection, and final evaluation.
""",
        "Every feature needs a timestamp at which it genuinely became knowable.",
        "A pivot needs three right bars. When is it available?",
        ["At the pivot immediately", "After those three bars complete", "Before the pivot"],
        1,
        "Confirmation delay is real information delay.",
    ),
    _chapter(
        "human_costs",
        "human",
        "Testing honestly",
        "Costs, fills and adverse selection",
        8,
        """
A chart price is not automatically tradable. Results can change through spread,
commission, slippage, gaps, partial fills, queue position, latency and market
impact.

Adverse selection means an order may fill precisely because conditions are
becoming unfavorable. Test higher costs and worse fills. Separate signal quality
from execution assumptions.
""",
        "A forecast becomes useful only after surviving realistic execution.",
        "Why can passive fills look too favorable?",
        [
            "Limit orders remove risk.",
            "Fills can occur disproportionately before unfavorable moves.",
            "Spread is guaranteed profit.",
        ],
        1,
        "The fact that an order filled can itself contain information.",
    ),
    _chapter(
        "human_risk",
        "human",
        "Testing honestly",
        "Risk is more than a stop",
        8,
        """
A stop controls one modeled path; it does not guarantee a fill. Evaluate leverage,
gaps, correlated positions, concentration, drawdown depth and duration, clustered
losses and operational failure.

Within a simulation, position size can be derived from a predefined hypothetical
risk budget and modeled stop distance. This demonstrates exposure mechanics; it
does not prescribe an appropriate size for any real person or account. Risk
controls do not create an edge and cannot make simulated results predictive.
""",
        "Risk management protects the experiment and the account; it does not repair weak logic.",
        "What is hidden by two strongly correlated positions?",
        ["Nothing", "A larger shared exposure", "Guaranteed diversification"],
        1,
        "Nominal position count can conceal one concentrated factor exposure.",
    ),
    _chapter(
        "human_validation",
        "human",
        "Avoiding overfitting",
        "When a good backtest may be noise",
        4,
        """
PocketQuant makes it easy to test many ideas quickly. That also makes it easy to
find a strategy that looks good by chance. If you test 100 strategies, one may
fit the accidents in that particular history even when it captures no repeatable
pattern. This is overfitting.

A backtest shows what one exact rule produced on one historical period under the
chosen assumptions. It cannot guarantee future results.

When a result looks unusually strong, ask:

1. How many versions were tested?
2. Which data influenced the final rule?
3. Was a later period left untouched until the rule was finished?
""",
        "A strong historical result can be an accident of the search that found it.",
        "Why does testing 100 strategies change how the best result should be interpreted?",
        [
            "The selected result was the winner of many opportunities to look good by chance.",
            "Every additional strategy guarantees stronger future results.",
            "Historical noise disappears after enough strategies are tested.",
        ],
        0,
        "The search process is part of the evidence and must be reported with its winner.",
    ),
    _chapter(
        "overfitting_selection",
        "human",
        "Avoiding overfitting",
        "The winner remembers every test",
        4,
        """
If you test 100 rules and show only the strongest one, you are showing the winner
of 100 chances to fit noise. This is **selection bias**.

**Multiple testing** includes every strategy, market, interval, threshold, date
range, calibration setting, and meaningful revision you tried. Each change is
another opportunity to find a lucky result.

Keep a short experiment log:

- write the idea before viewing the result;
- record each meaningful version and data period;
- keep failed and neutral runs as well as the winner;
- record why one version was selected.

Any result used to choose or revise the strategy is development evidence. It
cannot also be an independent check of that same choice.
""",
        "The number of attempted variations belongs in the interpretation of the selected result.",
        "What is selection bias in a strategy search?",
        [
            "Showing the winner after many trials as though it were the only trial.",
            "Keeping a record of failed variants.",
            "Testing a frozen rule on later untouched data.",
        ],
        0,
        "Selecting the best outcome from many trials systematically favors lucky historical results.",
    ),
    _chapter(
        "overfitting_holdout",
        "human",
        "Avoiding overfitting",
        "Calibration and the walk-forward window",
        5,
        """
**Calibration** allows adaptive conditions to gather past observations before
simulated entries begin. By default, this is the first 30 percent of the data.
Counters and statistics update while entries are paused. Calibration does not
train the language model or rewrite the DSL.

The **walk-forward test window** lets you pick any chronological share from 1 to
100 percent and simulate the strategy on that part. You can use it like this:

1. Build and adjust the strategy on an earlier period.
2. Freeze the DSL, calibration setting, costs, and measurement.
3. Check the frozen strategy once on a later period you did not use to design it.

Adaptive values may keep updating because their fixed update rule is already in
the DSL. That is not the same as revising the strategy after seeing the result.

If you inspect the later result and then revise the strategy or window, that
period becomes development data. A fresh check needs another unused period. This
improves the experiment, but it still cannot guarantee future results.
""",
        "Calibrate adaptive memory, freeze the experiment, then check a later unused period.",
        "What does PocketQuant's calibration period do?",
        [
            "It lets causal adaptive features collect earlier observations while entries are blocked.",
            "It trains the language model on historical prices.",
            "It guarantees that the selected test window is independent.",
        ],
        0,
        "Calibration supplies chronological feature history without fitting an AI or rewriting the DSL.",
    ),
    _chapter(
        "overfitting_leakage",
        "human",
        "Avoiding overfitting",
        "Leakage: when later facts enter too early",
        4,
        """
**Leakage** means that an early simulated decision uses information that became
available only later. The backtest is then invalid even if the DSL looks precise.

Examples include:

- using a candle's final close before it completed;
- placing a pivot before its confirmation bars existed;
- using centered windows or backward filling from later rows;
- calculating a threshold from the full history before simulating early rows;
- choosing a parameter after inspecting the later test window.

For every column, ask: **what exact timestamp made this value knowable?** Rolling
calculations may use only information available at that point.

Overfitting and leakage are related but different. An overfit rule can be
calculated honestly but match noise. Leakage lets the simulation know the future.
""",
        "Every input needs a timestamp showing when it first became genuinely available.",
        "Which example is leakage?",
        [
            "Fitting a percentile threshold on the full history before testing its early rows.",
            "Calculating an indicator from current and earlier completed candles only.",
            "Recording every tested parameter variant.",
        ],
        0,
        "The early simulation receives information summarized from rows that had not happened yet.",
    ),
    _chapter(
        "overfitting_interpretation",
        "human",
        "Avoiding overfitting",
        "Describe what the experiment actually showed",
        4,
        """
Describe the experiment before highlighting its best number. Record the rule,
data window, costs, number of attempted versions, and whether the later period
was still untouched. Include failed runs.

Use language that matches the evidence:

- **Too strong:** `The strategy works.`
- **Precise:** `Under these historical data and cost assumptions, the frozen
  rule produced this result in the selected later period.`

Do not rescue a failed test by changing the claim after seeing it. Record the
failure and treat a revision as a new experiment. These habits make historical
simulations easier to audit. They do not turn past performance into a forecast,
recommendation, or guarantee.
""",
        "A conclusion should describe the tested procedure and its limits, not promise what happens next.",
        "Which statement is supported by a backtest?",
        [
            "The rule will remain profitable.",
            "The frozen rule produced the reported result under the stated historical assumptions.",
            "The selected parameters are objectively optimal.",
        ],
        1,
        "The precise statement stays inside the data, rule, and assumptions that were actually tested.",
    ),
    _chapter(
        "human_ideas",
        "human",
        "Building observations",
        "From market mechanism to measurable claim",
        8,
        """
Begin with a possible mechanism: risk transfer, forced flows, delayed information,
behavioral persistence, institutional constraints or liquidity provision. Ask who
is on the other side, why the effect might persist, its capacity and its failure
conditions.

Translate the mechanism into the simplest measurable prediction. Momentum,
reversion, carry and relative value are families of claims, not automatic
strategies.
""",
        "A useful observation has a plausible source and a falsifiable numerical expression.",
        "What is the strongest starting point?",
        [
            "Random indicator combinations",
            "A mechanism with a measurable prediction",
            "The best-looking recent chart",
        ],
        1,
        "Mechanism-led claims are easier to challenge and monitor.",
    ),
]


ADAPTIVE_STRATEGY_CHAPTERS = [
    _chapter(
        "adaptive_strategies",
        "human",
        "Adaptive strategies",
        "Why should a rule change?",
        5,
        """
A fixed rule always uses the same number. If its limit is five, it remains five
whether the market has changed or not. That simplicity is useful, but sometimes
the number itself describes behavior that can change. An uptrend may now last
longer, contain more higher lows, or move with wider swings than the uptrends in
an older sample.

Gold makes the problem easy to see. Gold is often labelled **XAUUSD** on charting
platforms; PocketQuant's Yahoo Finance examples use the ticker **`GC=F`**. During
a long gold bull market, it can be difficult for a long-only historical
simulation not to finish positive. The result may mainly reflect gold rising,
not a useful entry rule.

That makes `did it make money?` a weak question for this sample. A more useful
question is whether the rule can describe how those long uptrends themselves
change: how long they last, how many higher lows they contain, and how many
qualifying returns to the lower trendline occur.

An adaptive strategy calculates one of its numbers from earlier observations.
It does **not** mean that an AI quietly rewrites the strategy. You define exactly:

- what the program observes;
- when an observation begins and ends;
- how completed observations are combined;
- when the new number may first be used.

The same candles still produce the same number and the same simulated actions.
The rule for changing the number is written before the backtest begins.

There are two useful forms. A candle-by-candle rule can change a threshold as a
known value such as trend length changes. A period-by-period rule can learn from
completed uptrends, ranges, or gaps and use that result in the next period.

This matters because a permanent value such as `five higher lows` is only a
description of one sample. Measuring completed gold trends lets the simulation
check whether that description is still true instead of assuming that it must
remain true forever.
""",
        "Adaptation means calculating a visible rule input from earlier data, not allowing hidden changes.",
        "When is an adaptive rule still repeatable?",
        [
            "When the program may change it freely",
            "When its observation and update rules are defined before the test",
            "When the latest result is manually selected",
        ],
        1,
        "A predefined update rule produces the same changes from the same completed data.",
    ),
    _chapter(
        "adaptive_event_pulse",
        "code",
        "Adaptive strategies",
        "Where the start and end marks come from",
        5,
        """
Where do the start and end marks come from? The counter does not discover an
uptrend by itself. They are ordinary feature columns that we create first.

For the gold example, confirmed pivot highs and lows are first turned into a
`structure_state` column. Think of it as a label attached to every candle:

- `1`: the confirmed structure is an uptrend;
- another value: that uptrend state is not active.

Now `event_pulse` watches the label. Think of it as a doorbell. The first candle
that changes into 1 becomes the start mark. The first candle that changes away
from 1 becomes the end mark.

```text
Candle:             1   2   3    4    5   6
Uptrend label:      no  no  yes  yes  yes  no
Start mark:         .   .   1    .    .    .
Higher-low mark:    .   .   .    1    .    .
End mark:           .   .   .    .    .    1
```

We name the two new columns `uptrend_start` and `uptrend_end`. A third pulse can
watch the confirmed higher-low column and become `higher_low_event`. The names
are chosen in the DSL. Their values are calculated from the candles; nobody
types the start or end manually while the backtest is running.

The same idea works outside trends. A source column could describe whether a
gap exists, whether price is above a line, or whether a pivot has just become
available. The pulse marks the exact moment instead of repeating the condition
on every candle.

For the exact modes and copyable DSL syntax, search `event_pulse` in the feature
lookup.
""",
        "A pulse converts a lasting condition into one precisely timed event.",
        "Why not count every candle for which an uptrend state equals 1?",
        [
            "It would count the duration rather than the one start event",
            "The number 1 cannot be counted",
            "States are unavailable to features",
        ],
        0,
        "A persistent state repeats; a pulse marks only its transition.",
    ),
    _chapter(
        "adaptive_event_count",
        "code",
        "Adaptive strategies",
        "Count only while the trend is active",
        7,
        """
Think of `event_count` as a fresh tally sheet.

```text
Start       higher low   higher low   higher low       End
  |              |            |            |            |
open sheet       1            2            3       completed = 3
```

A counter receives three columns that already exist:

1. **Start:** the one-candle bell created when the uptrend begins.
2. **Event:** the one-candle bell created whenever a confirmed higher low appears.
3. **End:** the one-candle bell created when the uptrend finishes.

The start opens the sheet. Each event adds one mark. The end closes the sheet
and makes the total available. The counter only performs this bookkeeping; the
earlier features remain responsible for defining an uptrend and a higher low.

The value we need for learning is the finished total: in the picture it is 3.
The counter can also show the current tally while the trend is still active,
keep the most recent finished number available, or report how long the sheet
has been open. Those choices have precise output names in the lookup.

By default, the start and end candles are not included in the count. A time
limit called `maximum_duration` can discard a sheet if its end never arrives.
With no time limit, the sheet may remain open for as long as necessary. There is
no count ceiling: 100 valid events produce a count of 100.

Sometimes one kind of event supplies both boundaries. To count volatility
spikes between fair value gaps, the first gap opens the sheet and the next gap
closes it. That second gap can immediately open the next sheet.

Search `event_count` in the feature lookup for the exact inputs, the complete
output list, the repeated-boundary form, and copyable DSL syntax.
""",
        "A counter measures selected events only inside the period your pulses define.",
        "Which output appears once when a valid period closes?",
        ["completed", "running", "active"],
        0,
        "Completed is the sparse final result; running and active describe an open period.",
    ),
    _chapter(
        "adaptive_episode_memory",
        "code",
        "Adaptive strategies",
        "One finished trend gives one number",
        6,
        """
When an uptrend ends, its tally sheet produces one number. If three completed
gold uptrends contained 4, 5, and 6 higher lows, the stored observations are
simply:

```text
Finished trend 1: 4
Finished trend 2: 5
Finished trend 3: 6
Mean:             5
```

`observation_statistic` calculates that mean. It reads one result per finished
trend, so a 300-candle trend still gets one vote and a 30-candle trend gets one
vote.

This is different from `rolling_mean`. A rolling mean asks about the latest
candles. It does not mean `the latest ten completed uptrends`. Blank space
between trend endings can therefore make a candle window answer a different
question.

You choose how many finished trends to remember and how many are required before
the first mean becomes available. If the result controls a count, you also
choose how to round it. The system does not silently add a minimum or maximum.

Search `observation_statistic` in the feature lookup for mean, median,
percentile, rounding, sample-size, and output syntax.
""",
        "Use an observation statistic when every completed period should have one equal vote.",
        "Why is a candle-based rolling mean not the exact mean of the latest ten completed uptrends?",
        [
            "It selects a candle window rather than ten sparse completed observations",
            "Means cannot use event data",
            "Uptrends have no end event",
        ],
        0,
        "Observation statistics count finite completed observations, not candle spacing.",
    ),
    _chapter(
        "adaptive_calibration",
        "code",
        "Adaptive strategies",
        "Let adaptive memory warm up first",
        5,
        """
An adaptive feature may not have a useful value on the first row. `event_count`
must see a start, the events inside it, and an end before it can emit one completed
total. `observation_statistic` may then require several completed totals before
its mean becomes available.

PocketQuant handles this with an external **calibration period**:

1. It fetches the full requested history and compiles the strategy once.
2. Every feature is calculated forward in chronological order. A row can use only
   information available on that row or earlier rows.
3. By default, the first 30 percent of rows are calibration rows. Adaptive pulses,
   counters, and observation statistics update normally, but simulated entries
   are blocked.
4. After calibration, simulated entries are evaluated only inside the selected
   chronological test window. Its size can be selected from 1 to 100 percent.

Fetching all rows before compilation does not give an early row knowledge of a
later row. Causality is still enforced inside every feature calculation. The
calibration gate merely allows earlier completed events to create the state that
is available when the test begins.

This is **not model training**. PocketQuant does not train the LLM on market data,
fit a hidden predictive model, or modify the strategy DSL during calibration.
The DSL already states the complete update rule. Calibration only runs that fixed
rule on earlier rows while preventing entries.

Thirty percent is a default, not a scientifically correct value for every rule.
A counter that needs many completed trends may still have too few observations;
a simple adaptive feature may need less. Changing the calibration share or test
window after seeing results creates another historical trial and must be reported
as such.
""",
        "Calibration gives fixed causal update rules earlier observations before entries are evaluated.",
        "What happens during adaptive calibration?",
        [
            "Causal features update while simulated entries remain blocked.",
            "The LLM learns new market parameters.",
            "Future rows are copied into early feature values.",
        ],
        0,
        "The feature state warms up chronologically; neither the DSL nor an AI model is trained.",
    ),
    _chapter(
        "adaptive_update_order",
        "code",
        "Adaptive strategies",
        "Do not let a trend teach itself",
        5,
        """
The order is the most important part:

```text
finish a period -> emit its observation -> update the number -> keep that number fixed for the next period
```

An unfinished uptrend may not change the quota that controls that same uptrend.
Its final number of higher lows is not known yet. Letting a partial count change
the current quota would mean that later candles can change a rule already used
on earlier candles.

The safe workflow is ordinary bookkeeping:

1. Open a sheet when the uptrend starts.
2. Add marks while it is active.
3. Close the sheet when the uptrend ends.
4. Add its completed total to the historical sample.
5. Use the updated result only in the following uptrend.

Adaptation does not guarantee a better simulation. A small sample can move too
much, and a long sample can respond slowly. Both choices are visible parameters
that can be compared with the original fixed rule. The later anti-overfitting
section explains how to make that comparison honestly.
""",
        "A completed period may update the following period, never its own earlier decisions.",
        "When may a finished uptrend's count first change the trading quota?",
        [
            "At the start of that same uptrend",
            "After it ends, for the following uptrend",
            "Before its final higher low is known",
        ],
        1,
        "The completed count becomes known at the end boundary and can only affect later candles.",
    ),
    _chapter(
        "adaptive_higher_low_quota",
        "code",
        "Adaptive strategies",
        "Gold example: higher lows per uptrend",
        9,
        """
This is the exact reason `event_pulse`, `event_count`, and
`observation_statistic` were added.

Suppose a long-only gold strategy simulates entries when price returns to the
lower line of an uptrend. In a long gold bull market, the overall result can look
positive even when the entry timing contributes very little. A fixed rule might
permit five qualifying retests in every uptrend. But why five? If the structure
of completed gold uptrends changes, five remains an old assumption.

Here is the whole path, starting with ordinary gold candles:

```text
Gold OHLCV candles
        |
confirmed pivot highs and lows
        |
an uptrend label on every candle
        |
start mark + higher-low marks + end mark
        |
one finished higher-low count for each uptrend
        |
mean of the latest finished counts
        |
quota held fixed during the next uptrend
```

Nothing in that chain appears magically. Pivot features create the confirmed
points. `structure_state` creates the per-candle uptrend label. `event_pulse`
turns changes and confirmed higher lows into one-candle marks. `event_count`
counts the higher-low marks between the start and end marks. Finally,
`observation_statistic` calculates the mean of those finished counts.

A separate feature marks each qualifying return to the lower trendline. A
counter then shows how many of those returns have occurred in the current
uptrend. A comparison asks whether that current number is still at or below the
fixed quota. If it is, the retest may produce a simulated entry. Signals, available
equity, margin, and risk rules can still produce fewer fills.

For copyable syntax, search the feature lookup in this order:
`structure_state`, `event_pulse`, `event_count`, and
`observation_statistic`.

### See the number change

Imagine the latest five completed uptrends contained `4, 5, 5, 5, 6` higher
lows. Their mean is exactly 5, so the next uptrend uses a quota of 5.

Now suppose that next uptrend eventually completes with 10 higher lows. It does
not receive a larger quota while it is still running. Only when it ends does 10
enter the sample:

```text
(4 + 5 + 5 + 5 + 6 + 10) / 6 = 5.83 -> rounded quota = 6
```

The **following** uptrend therefore uses 6. If later completed uptrends contain
fewer higher lows, the mean can fall again. There is no arbitrary ceiling: if
the measured mean were 100, the numerical quota would be 100, while capital and
the remaining strategy conditions would still determine how many simulated
entries can actually occur.

This is why adaptation is useful. The strategy no longer assumes that the shape
of an old set of gold uptrends must remain unchanged. It measures the recent
completed examples and changes a clearly named number for future simulations.
The entire process remains visible, repeatable, and testable against the simpler
fixed rule.

### Quick reminder: read the avoiding-overfitting section

An adaptive rule has more choices than a fixed rule: the sample length, minimum
number of completed trends, rounding method, event definitions, and fitted
trendline parameters. Those choices make it easier to match historical noise by
accident. Continue with **When a good backtest may be noise** and the lessons
that follow. They explain how to
test whether the adaptive rule adds anything beyond simply holding gold through
a rising sample.
""",
        "Completed trends teach the quota; the quota stays fixed during the next trend.",
        "A running uptrend takes the historical quota from 5 toward 6. When may it use 6?",
        [
            "Immediately, before the uptrend ends",
            "Only after it ends, in the following uptrend",
            "Retroactively on its earlier retests",
        ],
        1,
        "The final count is unknown until the uptrend ends, so the updated quota applies only afterward.",
    ),
]

next(
    chapter
    for chapter in ADAPTIVE_STRATEGY_CHAPTERS
    if chapter["id"] == "adaptive_higher_low_quota"
)["chapter_links"] = [
    ("Read next: Avoid overfitting", "human_validation"),
]

_adaptive_insert_index = next(
    index
    for index, chapter in enumerate(CORE_CHAPTERS)
    if chapter["id"] == "human_determinism"
)
CORE_CHAPTERS[_adaptive_insert_index:_adaptive_insert_index] = ADAPTIVE_STRATEGY_CHAPTERS


next(
    chapter for chapter in CORE_CHAPTERS if chapter["id"] == "ai_one_minute"
)["dsl_example"] = """{
  "strategy_id": "btc_rsi_oversold_intro",
  "direction": "long",
  "execution_price_col": "1h_BTC-USD_close",
  "comparisons": [
    {
      "id": 1,
      "class": "1",
      "field_a": "(1h_BTC-USD_rsi-14)",
      "operator": "<",
      "field_b": 30,
      "cross": true
    },
    {
      "id": 2,
      "class": "2",
      "field_a": "(1h_BTC-USD_rsi-14)",
      "operator": ">",
      "field_b": 50,
      "cross": true
    }
  ],
  "entry_if": ["(1)_true"],
  "pause_if": [],
  "exit_if": ["(2)_true"],
  "risk_management": {
    "stop_loss_pct": 3
  }
}"""


HUMAN_FRIENDLY_INTRO_CHAPTERS = [
    _chapter(
        "welcome_trader",
        "human",
        "Start here",
        "Hello, Trader",
        2,
        """
Hello, Trader.

We know you are probably not here to read tutorials. The next chapter lets you
use **Natural Language** to describe an educational rule set and receive a
historical simulation within seconds. You do not need to learn the DSL first.

Still, a short introduction will help you turn ideas into market simulations
more clearly. PocketQuant can translate ordinary language into deterministic
rules, but the quality of an experiment still depends on what you ask it to
test. The next few short chapters explain what a strategy really is, when a
backtest evaluates a simulated action, and how to describe an observation without becoming
lost in technical language.

Nothing here asks you to become a programmer before running a first experiment.
After that demonstration, the course explains research discipline and how the
simulation works, giving you control over what the computer actually evaluates.
""",
        "You can run a first strategy immediately; the short foundation makes later experiments clearer.",
        "Which route is valid?",
        ["Both immediate testing and the short foundation", "Only DSL coding", "Only reading"],
        0,
        "PocketQuant supports an immediate NL start and a deeper deterministic workflow.",
    ),
    _chapter(
        "discipline_is_key",
        "human",
        "Start here",
        "What is discipline?",
        4,
        """
You have likely heard “discipline is key” before—perhaps from a trading guru,
perhaps from someone you admire. But what does discipline actually mean?

To us, it means turning intuition into rigorous rules. You may be able to draw a
trendline immediately when looking at a chart. A computer cannot see “the obvious
trend” unless you explain precisely how it is constructed.

In PocketQuant, that could mean:

1. Identify local highs or lows according to rules you choose.
2. Confirm those points without using future information prematurely.
3. Fit a line through them with a predefined algorithm.
4. Measure price, slope, distance, touches, or breaks numerically.
5. Define deterministic conditions that turn those measurements into actions.

Do not worry—you do not have to formalize every vague idea alone. The AI can
help translate language such as “a clean rising support line” into explicit
lookbacks, pivot rules, fitting methods, and thresholds. The backtester also
provides a large library of indicators and price-action features, so even when
you write DSL yourself, you do not have to reinvent the mathematics.

This is the practical meaning of discipline: not suppressing every intuition,
but making each intuition clear enough that the same data always produces the
same simulated action. You can now create a simple strategy experiment, or
continue to *How the backtest works*. Understanding it helps you interpret results.
""",
        "Research discipline means converting an intuition into explicit, repeatable, auditable rules.",
        "What does discipline mean here?",
        ["Repeatable numerical rules", "Ignoring all intuition", "Following a personality"],
        0,
        "An intuition becomes testable only after its inputs and decisions are defined.",
    ),
    _chapter(
        "how_backtesting_works",
        "human",
        "Start here",
        "How the backtest works",
        5,
        """
A backtest is a replay, not a prediction machine. It moves through historical
data in chronological order and repeatedly asks three questions:

1. **What information is available now?** A candle is only known after it has
   completed. A pivot that requires later confirmation is only available after
   that confirmation delay.
2. **What simulated action do the rules permit now?** Indicators and features create numerical
   measurements. Comparisons turn those numbers into true or false facts.
   Entry, pause, and exit logic decides what action those facts permit.
3. **When does it simulate a trade?** A signal calculated from a completed candle
   cannot assume a fill at an earlier price. The engine applies its hypothetical
   execution, position, cost, and risk rules before recording a simulated trade.

The result page is therefore an audit trail. Signal counts tell you whether the
rule activated. Paused signals reveal blocked simulated entries. Trades show what
the engine simulated. Equity and drawdown describe the hypothetical path under the
chosen assumptions.

A positive simulated result does not establish that a strategy is suitable or
will work in the future. A backtest can be wrong because of data, assumptions,
costs, implementation mistakes, or overfitting. Its purpose is narrower: it
reports what these exact rules produced inside this historical simulation.
""",
        "A causal backtest separates available information, rule evaluation, and later execution.",
        "What does a backtest establish?",
        ["What exact rules did in a simulation", "Guaranteed future performance", "Investment advice"],
        0,
        "Historical simulation tests a defined rule set under defined assumptions.",
    ),
]

HUMAN_FRIENDLY_INTRO_CHAPTERS[0]["chapter_links"] = [
    ("Continue: Your first strategy", "ai_one_minute"),
]
HUMAN_FRIENDLY_INTRO_CHAPTERS[1]["chapter_links"] = [
    ("Create a simple strategy", "ai_one_minute"),
    ("Continue: How the backtest works", "how_backtesting_works"),
]
HUMAN_FRIENDLY_INTRO_CHAPTERS[2]["chapter_links"] = [
    ("Create your first strategy", "ai_one_minute"),
]


FEATURE_GROUPS = [
    (
        "feature_numeric",
        "Numerical foundations",
        [
            "true_range", "atr", "formula", "linear_transform", "rolling_min", "rolling_max", "rolling_mean",
            "observation_statistic", "rolling_std", "rolling_mad", "rolling_volatility",
            "rolling_percentile", "zscore", "normalized_distance", "change",
        ],
        """
These functions establish scale, arithmetic, history and relative position. ATR and true range
measure movement in price units. Rolling statistics describe the recent sample.
`normalized_distance` turns `source - reference` into comparable ATR or volatility
units. `rolling_percentile` and `zscore` describe location relative to history.
`formula` safely creates a candle-by-candle numerical row from `+`, `-`, `*`, or
`/`. LiteScript normally inserts it for you, so a named ratio or spread can feed
any later feature without special syntax.

Typical chain: calculate ATR, calculate a level, then calculate the signed distance
between price and that level divided by ATR.

Features can also consume other features candle by candle. For an adaptive filter,
calculate volatility with `rolling_volatility`, rank it with `rolling_percentile`,
and create a changing permitted percentile with `linear_transform`. For example,
transforming a trend-length column with bounds of 30 and 100 requires volatility
to be in the bottom 30 percent when the trend length is 30. The permitted percentile
then rises by one point on every additional trend candle. At 100, every valid
volatility percentile passes, so the filter has effectively disappeared.
""",
        "Which function makes a distance comparable across differently priced markets?",
        ["normalized_distance", "rolling_max", "true_range"],
        0,
    ),
    (
        "feature_motion",
        "Motion and path",
        [
            "slope", "acceleration", "path_length", "movement_efficiency",
            "direction_changes", "maximum_excursion", "maximum_break_distance",
            "break_distance", "recovery_fraction", "piecewise_trend",
        ],
        """
Motion functions distinguish net direction from the path taken. Slope measures
rate of change; acceleration measures changing slope. Path length records total
travel, while movement efficiency compares net displacement with that travel.
Excursion and recovery functions measure movement relative to a dynamic reference.
""",
        "Which function distinguishes a straight move from a noisy path with the same net change?",
        ["movement_efficiency", "break_distance", "acceleration"],
        0,
    ),
    (
        "feature_candles",
        "Candle geometry",
        [
            "candle_body", "candle_range", "upper_wick", "lower_wick",
            "body_to_range", "close_location", "candle_overlap", "gap_size",
        ],
        """
These functions expose candle measurements rather than named candle patterns.
Comparisons can define pin bars, rejection, engulfing, displacement or overlap
using explicit ratios and thresholds. `close_location` runs from zero at the low
to one at the high.
""",
        "Which function returns the close's position inside the candle?",
        ["close_location", "candle_overlap", "gap_size"],
        0,
    ),
    (
        "feature_pivots",
        "Confirmed pivots and swings",
        [
            "pivot_price", "last_pivot_price", "pivot_age", "pivot_spacing",
            "pivot_prominence", "swing_size", "swing_duration", "swing_direction",
            "filter_points", "significant_swing_price", "select_points",
        ],
        """
`pivot_price` emits a sparse confirmed point after `right_bars`; it never exposes
the pivot early. Other functions hold, age, filter, measure or select those sparse
points. Swing functions combine confirmed highs and lows into size, duration and
direction measurements.
""",
        "Why does `pivot_price` need `right_bars`?",
        ["To confirm the pivot causally", "To predict future highs", "To remove warmup"],
        0,
    ),
    (
        "feature_trends",
        "Structural trends and fitted lines",
        [
            "trend_points", "fit_trendline", "trendline_error",
            "trendline_touch_count", "trendline_strength",
        ],
        """
`trend_points` filters sparse points into increasing or decreasing sequences.
`fit_trendline` turns those points into a price, slope, total percentage change,
fit score, point count, age or state. Error, touches and strength measure how the
observed price relates to the fitted line. Comparisons decide acceptable slope,
fit and distance.

When a trend-point sequence feeds a fitted line directly, the fitter uses every
point that was causally known when the sequence became confirmed. Five required
points therefore means five points, while a structural reset clears the old
sequence instead of mixing two trends.
""",
        "What should comparisons use to test whether a line exists at a sensible price?",
        ["The fitted price and fit score", "A hard-coded zero", "The strategy name"],
        0,
    ),
    (
        "feature_curves_channels",
        "Curves and channels",
        [
            "fit_curve", "fit_trend_channel", "channel_position", "channel_width",
        ],
        """
`fit_curve` exposes value, first derivative, second derivative and fit score.
`fit_trend_channel` exposes upper, center, lower, width, slope and quality.
`channel_position` maps the lower boundary to zero and upper boundary to one;
values outside that interval represent excursions.
""",
        "What does a channel position above 1 mean?",
        ["Price is above the upper boundary", "Price is at the center", "No channel exists"],
        0,
    ),
    (
        "feature_levels",
        "Levels and zones",
        [
            "cluster_points", "price_cluster_level", "price_cluster_boundary",
            "support_zone", "resistance_zone", "level_touch_count",
            "level_violation_count", "level_rejection_size", "level_age",
            "select_active_level", "select_active_zone", "select_active_trendline",
        ],
        """
Clustering functions combine nearby confirmed points into numerical levels or
boundaries. The aliases clarify intended use but share deterministic clustering
logic. Touches, violations, rejection and age describe the level. Selection
functions choose among candidate columns by proximity or price.
""",
        "Why should support normally be represented by a numerical boundary rather than `support=true`?",
        ["It preserves distance and allows flexible comparisons", "It guarantees profit", "It removes chronology"],
        0,
    ),
    (
        "feature_level_time",
        "Crosses and time around levels",
        [
            "bars_beyond_level", "bars_since_cross", "event_pulse", "event_count",
            "event_window_extreme", "event_projection", "level_age",
        ],
        """
These functions turn temporal relationships into numbers. `bars_beyond_level`
counts a current consecutive run. `bars_since_cross` counts elapsed bars after a
directional crossing. Comparisons can then require five bars beyond a line or a
return within two bars without adding a new action language.

`event_window_extreme` handles a variable interval bounded by two events. It
excludes both event candles, records only the candles strictly between them, and
freezes the resulting minimum or maximum when the end event arrives in time.
Unlike a rolling window, unrelated candles outside those events are never used.
`event_projection` similarly freezes a fitted value and slope at an event, making
the later output equivalent to extending a ruler rather than refitting the line.
`event_pulse` marks the exact candle on which an observation happens.
`event_count` opens at one pulse, adds tally marks for selected pulses, and
closes at another pulse or at the next consecutive boundary.

### Event lifecycle

Suppose a trendline breaks at candle 100 and is retouched at candle 107.
`event_projection` stores the trendline price and slope at candle 100. On every
later candle it returns `stored_price + stored_slope * elapsed_bars`; newly
confirmed pivots cannot move that projected line.

`event_window_extreme` starts at the same break event, measures candles 101
through 106, and freezes its result when candle 107 supplies the end event. The
break and retouch candles are boundaries and are not included. With
`operation=min`, the output becomes the lowest value observed on candles
101-106. With `operation=max`, it becomes the highest. If no end event occurs
within `maximum_duration`, the observation expires and remains unavailable
instead of silently using a different window.

This separation is useful whenever a rule says "remember exactly what happened
between event A and event B." The projection preserves the reference object;
the event window preserves a measurement made while the setup was developing.
""",
        "How do you express “crossed back within two bars” numerically?",
        ["bars_since_cross <= 2", "level_age == 0 forever", "price == 2"],
        0,
    ),
    (
        "feature_gaps",
        "Gaps and persistent imbalance state",
        [
            "three_bar_gap_size", "last_gap_upper", "last_gap_lower", "gap_age",
            "gap_fill_percentage", "active_gap_count",
        ],
        """
`three_bar_gap_size` detects the completed formation. Boundary and age functions
retain the latest active gap until fill or expiry. Fill percentage measures
penetration, and active count reports simultaneous causal gap objects.
""",
        "Which outputs are needed to compare price with a persistent gap?",
        ["last_gap_upper and last_gap_lower", "Only the gap's name", "Future highs"],
        0,
    ),
    (
        "feature_ranges",
        "Ranges and compression",
        [
            "range_upper", "range_lower", "range_width", "range_position",
            "range_duration", "compression_score",
        ],
        """
Range functions expose boundaries, width, internal position and duration subject
to numerical width and slope constraints. Compression scores the current
volatility relative to its rolling range. Comparisons define breakout, retest or
false-break observations.
""",
        "Which output tells where price sits between range boundaries?",
        ["range_position", "range_duration", "compression_score"],
        0,
    ),
    (
        "feature_structure",
        "Market-structure states",
        [
            "structure_state", "structure_run_length", "last_structural_high",
            "last_structural_low",
        ],
        """
`structure_state` uses confirmed pivots: 0 unresolved, 1 higher-high/higher-low,
2 lower-high/lower-low, 3 expanding, 4 contracting. Run length measures
persistence, and structural high/low functions expose current reference prices.
""",
        "Which state represents higher highs and higher lows?",
        ["1", "2", "4"],
        0,
    ),
]

PORTFOLIO_STATE_GROUPS = [
    (
        "feature_portfolio_totals",
        "Portfolio totals and transformations",
        [
            "portfolio_equity",
            "cash_available",
            "gross_exposure_pct",
            "net_exposure_pct",
            "constant",
            "multiply",
            "linear_transform",
            "clip",
        ],
        """
These functions read the shared portfolio ledger or transform a previously
named runtime value. Percentage functions return percentage numbers such as
`30`; book weights and allocation fractions return decimals such as `0.30`.
Transformations are evaluated in the written order of `state_features`.
""",
        "Which function can keep a calculated allocation between explicit bounds?",
        ["clip", "portfolio_equity", "constant"],
        0,
    ),
    (
        "feature_portfolio_books",
        "Portfolio books, positions and exposure",
        [
            "position_active",
            "position_qty",
            "position_weight",
            "average_entry_price",
            "unrealized_pnl",
            "realized_pnl",
            "bars_in_position",
            "entry_count",
            "book_time_exposure",
            "calibration_exposure",
        ],
        """
A book is one named strategy sleeve in `portfolio.books`. These functions read
its current position, history, P&L, or exposure. Live runtime measurements and
frozen calibration measurements are separate: `book_time_exposure` changes as
the current simulation advances, while `calibration_exposure` reads the value
measured by the completed shadow-calibration period.
""",
        "Which function reads a frozen time-in-market measurement from calibration?",
        ["calibration_exposure", "position_qty", "bars_in_position"],
        0,
    ),
    (
        "feature_portfolio_order_groups",
        "Portfolio order-group state",
        [
            "order_group_order_count",
            "order_group_pending_count",
            "order_group_filled_count",
            "order_group_fill_fraction",
            "order_group_notional_filled",
            "order_group_average_fill_price",
            "order_group_complete",
            "order_group_age",
            "order_group_last_fill_age",
        ],
        """
An order group turns one activation into related child orders, such as a
ten-level support-zone ladder. These functions expose what has actually
happened to that group. Another book can therefore wait for an exact fill
count, a completed fraction, or the full group before submitting its own order.
Before activation, counts are zero and age or average-price values are
unavailable.
""",
        "Which function becomes 1 only after every created child order has filled?",
        ["order_group_complete", "order_group_age", "order_group_order_count"],
        0,
    ),
]


def _feature_reference_chapters():
    chapters = []
    documented = set()
    for chapter_id, title, functions, overview, question, choices, answer in FEATURE_GROUPS:
        rows = []
        for function_name in functions:
            registered = FEATURE_REGISTRY.get(function_name)
            if registered is None:
                continue
            documented.add(function_name)
            rows.append(
                f"#### `{function_name}`\n\n"
                f"**What it calculates:** "
                f"{FEATURE_EDUCATION_DETAILS.get(function_name, {}).get('description', registered.description)}\n\n"
                f"**Function call:** `{_feature_signature(function_name)}`\n\n"
                + (
                    f"**Inputs:** {FEATURE_EDUCATION_DETAILS[function_name]['inputs']}\n\n"
                    f"**Example:** `{FEATURE_EDUCATION_DETAILS[function_name]['example']}`\n\n"
                    f"**Output:** {FEATURE_EDUCATION_DETAILS[function_name]['output']}\n"
                    if function_name in FEATURE_EDUCATION_DETAILS else
                    "**Inputs:** column inputs use `(interval_asset_column)`; numbers "
                    "set lookbacks, thresholds, distances, or ages; text choices split "
                    "by `|` select a mode. Inputs marked optional may be omitted. The "
                    "result is one numerical column under the feature name you choose.\n"
                )
            )
        lesson = f"{overview.strip()}\n\n### Functions\n\n" + "\n".join(rows)
        chapters.append(
            _chapter(
                chapter_id,
                "code",
                "Feature reference",
                title,
                max(6, len(functions)),
                lesson,
                "Each function creates a measurement; comparisons retain control of the final Boolean rule.",
                question,
                choices,
                answer,
                "The answer follows directly from the numerical contract of the function.",
            )
        )
    missing = sorted(set(FEATURE_REGISTRY) - documented)
    if missing:
        raise RuntimeError(f"Education curriculum is missing feature functions: {', '.join(missing)}")

    documented_portfolio_state = set()
    for (
        chapter_id,
        title,
        functions,
        overview,
        question,
        choices,
        answer,
    ) in PORTFOLIO_STATE_GROUPS:
        rows = []
        for function_name in functions:
            signature, description = PORTFOLIO_STATE_REFERENCE[function_name]
            details = PORTFOLIO_STATE_DETAILS[function_name]
            documented_portfolio_state.add(function_name)
            rows.append(
                f"#### `{function_name}`\n\n"
                f"**What it calculates:** {description}\n\n"
                f"**Function call:** `{signature}`\n\n"
                f"**Inputs:** {details['inputs']}\n\n"
                f"**Example:** `{details['example']}`\n\n"
                f"**Output:** {details['output']}\n"
            )
        lesson = (
            f"{overview.strip()}\n\n"
            "Define these calls inside `portfolio.state_features`; they are runtime "
            "portfolio measurements, not ordinary OHLCV feature columns.\n\n"
            "### Functions\n\n"
            + "\n".join(rows)
        )
        chapters.append(
            _chapter(
                chapter_id,
                "code",
                "Feature reference",
                title,
                max(6, len(functions)),
                lesson,
                "Portfolio-state functions turn earlier simulated fills and positions into numerical values.",
                question,
                choices,
                answer,
                "The answer follows directly from the numerical contract of the function.",
                "portfolio",
            )
        )
    missing_portfolio_state = sorted(
        set(PORTFOLIO_STATE_REFERENCE) - documented_portfolio_state
    )
    if missing_portfolio_state:
        raise RuntimeError(
            "Feature reference is missing portfolio-state functions: "
            + ", ".join(missing_portfolio_state)
        )

    chapters.append(
        _chapter(
            "feature_complete_syntax",
            "code",
            "Feature reference",
            "Complete market-feature syntax sheet",
            15,
            """
This is the complete compact reference used by Advanced model mode. Read it as
an API sheet after completing the grouped human explanations.

""" + FEATURE_LANGUAGE_GUIDE,
            "The same explicit feature contract can teach a person and constrain the strategy compiler.",
            "What remains responsible for turning feature numbers into entry or exit facts?",
            ["Comparisons", "The feature name", "The chart color"],
            0,
            "Feature functions calculate columns; comparisons retain Boolean control.",
        )
    )
    return chapters


DSL_FROM_ZERO_CHAPTER = _chapter(
    "dsl_complete_from_zero",
    "code",
    "DSL foundations",
    "Complete strategy construction guide",
    20,
    r"""
Use this complete shape as your starting point:

The values below are arbitrary syntax examples for a historical software
simulation. They are not recommended parameters or a proposed trading strategy.

```json
{
  "strategy_id": "btc_trend_example",
  "direction": "long",
  "execution_price_col": "1h_BTC-USD_close",
  "features": {},
  "comparisons": [
    {"id": 1, "class": "trend", "field_a": "(1h_BTC-USD_close)",
     "operator": ">", "field_b": "(1h_BTC-USD_ema-50)", "cross": false},
    {"id": 2, "class": "trigger", "field_a": "(1h_BTC-USD_rsi-14)",
     "operator": ">", "field_b": 45, "cross": true},
    {"id": 3, "class": "exit", "field_a": "(1h_BTC-USD_close)",
     "operator": "<=", "field_b": "(1h_BTC-USD_ema-50)", "cross": true}
  ],
  "entry_if": [["(trend)_true", "(trigger)_true"]],
  "pause_if": [],
  "exit_if": ["(exit)_true"],
  "risk_management": {"stop_loss_pct": 3, "take_profit_pct": 6}
}
```

### 1. JSON punctuation

`{}` contains named values, `[]` contains a list, text needs double quotes, and
items need commas. JSON uses lowercase `true` and `false` and permits no comments.
Required top-level keys are `strategy_id`, `direction`, `execution_price_col`,
`comparisons`, `entry_if`, `pause_if`, and `exit_if`.

### 2. Fields and indicators

A field is `(interval_asset_measurement)`: `(15m_BTC-USD_close)`,
`(1h_ETH-USD_ema-20)`, or `(1d_GC=F_rsi-14)`. Raw measurements are `open`,
`high`, `low`, `close`, and `volume`. Indicators with configurable history end
in `-N`. Search the reference box for every exact spelling.
`execution_price_col` uses the same name without parentheses.

### 3. Comparisons

Every comparison needs `id`, `class`, `field_a`, `operator`, `field_b`, and
`cross`. Operators are `>`, `>=`, `<`, `<=`, `==`, and `=!`. A constant such as
`45` is a bare number. `cross: false` means the condition remains true while it
holds; `cross: true` means only its false-to-true transition is true.

Arithmetic can be written as
`[(1h_BTC-USD_close) - (1h_BTC-USD_ema-20)]`. Append `.abs` for an absolute
value. A past point uses `_2-2-ago`. A range needs a reducer:
`(1h_BTC-USD_high)_1-20-ago.max`. Other reducers include `.min`, `.mean`,
`.std`, `.change`, and `.pct_change`.

### 4. Entry, pause, and exit

Actions reference comparison **classes**, not IDs. Outer list items are OR
alternatives; a nested list is an AND group. Thus
`[["(trend)_true", "(trigger)_true"], ["(breakout)_true"]]` means
`(trend AND trigger) OR breakout`. `pause_if` blocks a new entry but does not
close a position. Execution priority is exit, pause, then entry.

### 5. Feature functions

`features` creates named numerical columns. Its arguments use semicolons:

```json
"features": {
  "1h_BTC-USD_atr14":
    "atr(high=(1h_BTC-USD_high); low=(1h_BTC-USD_low); close=(1h_BTC-USD_close); lookback=14)"
}
```

A later feature may use that named column. Dependencies are ordered
automatically; cycles are rejected. Features calculate numbers and comparisons
turn those numbers into facts. Search any function to see exactly how it works
and which inputs it accepts.

### 6. Risk and debugging

Risk keys include `stop_loss_pct`, `take_profit_pct`, `max_daily_loss_pct`,
`max_weekly_loss_pct`, and `max_monthly_loss_pct`. `trailing_tp` accepts
`activate_at_pct`, `lock_in_pct`, and `hard_tp_pct`.

Debug in this order: JSON punctuation, provider asset name, exact field syntax,
defined classes, entry signals, paused signals, exit signals, then open trades.
This keeps a syntax failure separate from a strategy that is simply too strict.
""",
    "A strategy is data → numerical comparisons → Boolean classes → actions → execution.",
    "Which layer turns numerical measurements into Boolean facts?",
    ["Comparisons", "The strategy name", "Chart colors"],
    0,
    "Comparisons apply explicit operators to numerical operands.",
    "dsl_20m",
)


PORTFOLIO_CHAPTERS = [
    _chapter(
        "portfolio_three_modes",
        "code",
        "Portfolio DSL",
        "Three capability levels",
        3,
        """
The model settings now have three deliberately separate levels.

**Normal** uses the original compact DSL and ordinary indicators.
**Advanced functions** adds named numerical market features while preserving
the same comparisons and action clauses. **Advanced functions + portfolios**
adds a separate execution language for coordinated assets.

Portfolio mode does not replace the established DSL. OHLCV, indicators,
features, comparisons and classes still describe what happened in the market.
The optional `portfolio` block describes which book may place which order after
those facts become true.

Use the smallest level that can express the experiment. A one-market RSI rule
does not benefit from loading the portfolio language.
""",
        "Portfolio mode adds execution vocabulary after the existing signal compiler.",
        "Does enabling portfolio mode change the meaning of an existing comparison?",
        ["No", "Yes, all comparisons become orders", "Only on Bitcoin"],
        0,
        "The market-feature and comparison layers are shared unchanged.",
        "portfolio",
    ),
    _chapter(
        "portfolio_books_groups",
        "code",
        "Portfolio DSL",
        "Books, targets and order groups",
        5,
        """
A **market** identifies a tradable price series. A **book** is a named strategy
sleeve attached to one market. Two books may trade the same market while
keeping separate exposure, entries and P&L.

An ordinary order adds or removes quantity. A `target_position` instead
describes the total portfolio weight wanted by the strategy. If the target is
already reached, no extra order is created. This makes channel scaling and
rebalancing deterministic.

An **order group** creates related child orders. A support-zone ladder freezes
its upper and lower boundaries, activation equity and all child sizes when it
starts. Ten orders of 2% activation equity therefore represent exactly 20% of
that frozen equity, even if portfolio equity later changes.

Group state functions report how many orders exist, how many filled, their
average price and whether the group is complete. Another asset may use those
numbers in its own order rule.
""",
        "Named groups turn a collection of fills into measurable portfolio state.",
        "Why does a ladder freeze activation equity?",
        [
            "So ten 2% orders have one stable sizing base",
            "To predict the future equity curve",
            "To make every order fill immediately",
        ],
        0,
        "Changing equity at each fill would make the final ladder allocation drift.",
        "portfolio",
    ),
    _chapter(
        "portfolio_state_functions",
        "code",
        "Portfolio DSL",
        "Reading portfolio state",
        6,
        """
Portfolio state functions give the simulator access to facts created by earlier
simulated orders. They belong inside `portfolio.state_features`, not in the
ordinary market `features` block.

The functions fall into four practical groups:

- **Whole portfolio:** read equity, cash, gross exposure and net exposure.
- **One book:** read whether it is active, quantity, weight, average entry,
  open or closed P&L, bars held, entries and time exposure.
- **One order group:** read its order count, pending and filled orders, fill
  fraction, filled notional, average price, completion and age.
- **Transformations:** create a constant, multiply or linearly transform an
  earlier value, or clip it to explicit bounds.

Names matter. `book=gold_support` refers to a key in `portfolio.books`;
`group=gold_support_ladder` refers to a key in `portfolio.order_groups`.
Functions are calculated in the written order of `state_features`, so a later
function may use an earlier named result.

The lookup contains every available portfolio state function with its exact
signature, required inputs, example and output units. Search terms such as
`position`, `exposure`, `order_group`, `multiply`, or `clip`.
""",
        "Portfolio functions measure simulated state; they do not inspect future candles.",
        "Where is `order_group_complete` defined?",
        [
            "Inside portfolio.state_features",
            "Inside ordinary market features",
            "Inside the market-data ticker",
        ],
        0,
        "Order-group completion exists only after simulated child orders have been created and filled.",
        "portfolio",
    ),
    _chapter(
        "portfolio_calibration",
        "code",
        "Portfolio DSL",
        "Exposure-driven allocation",
        5,
        """
Portfolio state depends on simulated orders, so it cannot be precomputed like
RSI. The portfolio engine updates positions, equity, order groups and exposure
inside the chronological simulation.

Calibration uses a shadow portfolio. It simulates the requested books over the
calibration period, measures values such as time in market, freezes those
measurements, and then resets cash and positions before the selected test
window begins.

`calibration_exposure(book=gold_core; basis=time)` returns a fraction. A value
of `0.30` means that the shadow gold book held a position during 30% of
calibration bars. A later state feature could multiply that number by `1.5`,
producing a `0.45` equity fraction for a BTC strategy sleeve. The BTC momentum
signal still decides when to simulate an entry; the state-derived number
decides its permitted target size.

Orders remain causal. A BTC rule can observe the tenth gold fill only after
that fill exists, and its resulting order can execute no earlier than the next
eligible BTC bar.
""",
        "Shadow calibration measures strategy behavior without mixing calibration P&L into the test.",
        "When may BTC react to the final gold ladder fill?",
        [
            "On a later eligible BTC bar",
            "Before the gold fill",
            "Retroactively on the same unknown intrabar path",
        ],
        0,
        "The completed gold fill becomes information before a new BTC order is submitted.",
        "portfolio",
    ),
]


RESEARCH_CHAPTERS = [
    _chapter(
        "research_question_to_measurement",
        "human",
        "Research",
        "Ask a question the engine can count",
        5,
        """
Research mode is for questions that come before a strategy. You can ask what
usually happened after a market event, how long a state lasted, how volatile the
next period was, or whether two markets behaved differently after a condition.

The AI translates ordinary language directly into Research DSL and the engine
runs it. There is no approval screen. The answer appears first, while the exact
DSL, event dates, observations, and summary stay expandable underneath it.

A useful question still needs measurable nouns and verbs. “After gold declines”
must become an exact decline size and lookback. “No bullish move” must become a
price change, a high, or a named bullish event. The generated DSL makes every
assumption visible, so you can inspect what the computer actually counted.
""",
        "Research starts by turning a broad observation into an event that can be repeated exactly.",
        "Where can you see how an ordinary phrase was defined?",
        ["In the expandable Research DSL", "In a hidden model score", "In trade P&L"],
        0,
        "The Research DSL exposes each feature, threshold, event, horizon, and baseline.",
        "research",
    ),
    _chapter(
        "research_event_outcome_boundary",
        "code",
        "Research",
        "Events on the left, outcomes on the right",
        6,
        """
The most important rule is a hard boundary.

`features`, `comparisons`, and `events` describe what was knowable when an event
occurred. They are causal. For example, past NVDA and TSM returns may create a
rolling correlation, and a comparison can emit a pulse when that correlation
falls below zero.

`studies[].outcomes` then measures what came later: AAPL return after 20 bars,
realized volatility, maximum drawdown, another event count, or time until an
event. Forward outcomes cannot be referenced by comparisons or event rules.
They never enter the trading DSL.

Variable-length episodes use one shared end event. `time_to_event` measures the
duration, `return_to_event` measures price from the start to that exact end, and
`event_count_to_event` counts named observations strictly between the same two
boundaries. A fixed 20-bar return is not an episode return.

This split is why the engine may answer a question about the future of a past
event without introducing lookahead into the event definition.
""",
        "Fix the historical event first; only then inspect later observations.",
        "May `forward_return` define the event that it measures?",
        ["No", "Yes", "Only for gold"],
        0,
        "Forward functions exist only in the outcome layer and are unavailable to event logic.",
        "research",
    ),
    _chapter(
        "research_samples_baselines_censoring",
        "human",
        "Research",
        "Read the evidence, not only the average",
        7,
        """
The result reports how many event observations were retained and shows their
distribution. Median and the middle 50% often explain the sample better than
one average. The table also includes wider quantiles and a bootstrap interval
for the historical mean.

Overlapping event windows can reuse the same market move several times.
`drop_later` keeps the first event and ignores later anchors until the chosen
window ends. A baseline asks what happened on comparable non-event dates.
`unconditional` samples ordinary dates; `matched` searches for dates that were
similar on the causal columns named in `match_on`.

For “time until” questions, the data may end before the event occurs. That
observation is right-censored: the engine knows only that the wait was at least
that long. The survival table keeps this fact instead of pretending the event
happened at the end of the dataset.

These tools improve the description of historical observations. They do not
turn association into causation and do not guarantee a future result.
""",
        "Sample construction is part of the research claim and remains visible in the output.",
        "Why might later overlapping events be removed?",
        ["To avoid counting one future path repeatedly", "To increase the return", "To hide dates"],
        0,
        "Non-overlapping anchors make the retained observations less mechanically dependent.",
        "research",
    ),
    _chapter(
        "research_function_lookup",
        "code",
        "Research",
        "Research function map",
        6,
        """
The feature lookup contains two new groups.

**Research features** are causal measurements used before an event. They cover
returns, rolling correlation and covariance, beta, rolling regression,
relative strength, spreads, drawdowns, ranks, quantiles, skew, kurtosis,
autocorrelation, downside volatility, sums, and counts.

**Research outcomes** collect later information after an event. They cover
forward return and change, volatility, extremes, drawdown, path efficiency,
future event occurrence and count, time to event, return to a named end event,
event count to that same end event, and forward correlation.

Search by the function name to see its exact signature. If a question needs a
complex market structure first, Research DSL may also reuse the established
advanced price-action functions. Those remain causal and are compiled before
the event.
""",
        "Research features define the event; research outcomes describe what followed it.",
        "Where may `time_to_event` be used?",
        ["Only inside a study outcome", "Inside a strategy entry", "As an OHLCV column"],
        0,
        "Time to a future event is a research outcome, never a causal input.",
        "research",
    ),
]


EDUCATION_CHAPTERS = (
    HUMAN_FRIENDLY_INTRO_CHAPTERS[:1]
    + CORE_CHAPTERS[:1]
    + HUMAN_FRIENDLY_INTRO_CHAPTERS[1:]
    + CORE_CHAPTERS[1:5]
    + [DSL_FROM_ZERO_CHAPTER]
    + CORE_CHAPTERS[5:]
    + PORTFOLIO_CHAPTERS
    + RESEARCH_CHAPTERS
    + _feature_reference_chapters()
)
