"""Complete, beginner-first curriculum and reference for PocketQuant LiteScript.

The lesson order follows the useful learning pattern of compact coding courses:
one concept per page, an editable example on every practical page, and a separate
searchable reference.  The content is generated independently from Streamlit so
it can be tested for coverage and reused by another frontend later.
"""

from __future__ import annotations

from education_curriculum import REFERENCE_ENTRIES as ENGINE_REFERENCE_ENTRIES
from price_action_features import FEATURE_REGISTRY
from quant_script import _FEATURE_POSITIONAL, _INDICATORS, _RUNTIME_NAMES, _STATE_FUNCTIONS


DEFAULT_LITESCRIPT = """# A complete first LiteScript strategy
btc = asset(BTCUSD, 1h)
fast = ema(btc, 20)
slow = ema(btc, 50)

trend_started = cross_above(fast, slow)
trend_ended = cross_below(fast, slow)

entry = trend_started
exit = trend_ended

direction = long
execution = close(btc)
stop_loss = 4%
max_trades_per_setup = 1
"""


def _chapter(
    chapter_id: str,
    section: str,
    title: str,
    lesson: str,
    example: str = "",
    takeaway: str = "",
    minutes: int = 4,
) -> dict:
    return {
        "id": chapter_id,
        "section": section,
        "title": title,
        "lesson": lesson.strip(),
        "example": example.strip(),
        "takeaway": takeaway.strip(),
        "minutes": int(minutes),
    }


LITESCRIPT_CHAPTERS = [
    _chapter(
        "home",
        "Start here",
        "LiteScript Home",
        """
LiteScript is the short, human-readable language for PocketQuant simulations.
You name the market data you need, turn numerical rows into exact conditions,
and connect those conditions to simulated actions. PocketQuant translates the
script into the established Quant Script format before the existing deterministic
engine sees it. The language model does not calculate the result.

You do not need prior programming experience. Read the first pages in order and
run every example in the LiteScript workspace. Later sections cover every
language form, advanced feature, runtime field, portfolio order, and compatibility
tool exposed by the translator.
""",
        DEFAULT_LITESCRIPT,
        "LiteScript is a concise front end to the same deterministic engine, not a second backtester.",
        3,
    ),
    _chapter(
        "first_script",
        "Start here",
        "Your First Script",
        """
Every useful script needs three ideas: a numerical row, a condition, and an
entry rule. Here `rsi(...)` creates the row, `< 30` creates a true/false condition,
and `entry = oversold` tells the simulator when an entry signal exists.

Paste the example into LiteScript and press **Run Backtest**. The expandable
compiled view shows the exact Quant Script sent to the existing engine.
""",
        """rsi_value = rsi(btcusd, 1h)
oversold = rsi_value < 30

entry = oversold
execution = close(asset(btcusd, 1h))
stop_loss = 4%""",
        "A named numerical row becomes a condition through comparison; a condition becomes an action through assignment.",
        4,
    ),
    _chapter(
        "execution_model",
        "Start here",
        "How LiteScript Runs",
        """
PocketQuant reads declarations from top to bottom. A name must exist before a
later line can use it. Market indicators are prepared first, advanced features
are then ordered by their dependencies, comparisons produce boolean rows, and
the existing strategy engine handles orders and accounting.

LiteScript cannot import Python modules, run loops, mutate objects, or execute
arbitrary Python. This restriction makes the result inspectable and repeatable.
All chronology and lookahead protections remain those of the existing engine.
""",
        """btc = asset(BTCUSD, 1h)
price = close(btc)       # numerical row
average = sma(btc, 50)   # numerical row
above_average = price > average  # boolean row
entry = above_average""",
        "Order matters for names; execution remains inside the established validator and engine.",
        4,
    ),
    _chapter(
        "statements_names_comments",
        "Language basics",
        "Statements, Names, and Comments",
        """
One declaration normally occupies one line: `name = value`. Names may contain
letters, digits, and underscores, but cannot start with a digit. Use descriptive
names such as `slow_average` or `trend_retest`; they do not change the calculation.

Text after `#` is a comment. Blank lines and comments are ignored. Multi-line
function calls are allowed while their parentheses remain open.
""",
        """# Names make the rule readable
btc = asset(BTCUSD, 1h)
slow_average = sma(btc, 100)
price_above_slow_average = close(btc) > slow_average

entry = price_above_slow_average""",
        "Give every important row and condition one stable, descriptive name.",
        4,
    ),
    _chapter(
        "values",
        "Language basics",
        "Numbers, Percentages, Text, and Symbols",
        """
Plain numbers represent numerical parameters. A percentage such as `2.5%` is
translated to the percentage value `2.5`, which is the unit expected by current
risk settings and percentage sizing helpers. Durations such as `15min`, `1h`,
`1d`, and `1w` may be written without quotes.

Recognized choices such as `long`, `short`, `up`, `down`, `buy`, and
`robust_regression` may also be unquoted. Quote arbitrary text, custom ticker
symbols, output-column names, and identifiers containing spaces.
""",
        """btc = asset(BTCUSD, 15min)
direction = long
stop_loss = 2.5%
entry = close(btc) > 0

# A ticker that is not a built-in alias can be quoted:
# stock = asset("AAPL", 1d)""",
        "Percent signs and unquoted durations are syntax conveniences; each compiles to an ordinary existing DSL value.",
        4,
    ),
    _chapter(
        "assets_markets",
        "Market data",
        "Assets, Markets, and Timeframes",
        """
`asset(ticker, interval)` creates a reusable market. Built-in aliases include
`btcusd`, `ethusd`, `gold`, and `xauusd`; gold aliases resolve to the data ticker
`GC=F`. Supported intervals are `1m`, `5m`, `15m`, `30m`, `1h`, `4h`, `1d`,
`1w`, and `1mo`.

You may also pass an asset and interval directly to an indicator, for example
`rsi(btcusd, 15min, 14)`. Named markets are clearer when several rows share the
same asset or when a portfolio uses multiple assets.
""",
        """btc = asset(BTCUSD, 1h)
eth = asset(ETHUSD, 1h)
gold_daily = asset(gold, 1d)

btc_price = close(btc)
eth_price = close(eth)
entry = btc_price > 0""",
        "A market combines exactly one ticker and one interval and supplies the column prefix used by the old DSL.",
        5,
    ),
    _chapter(
        "ohlcv",
        "Market data",
        "OHLCV Rows",
        """
The five raw market functions are `open`, `high`, `low`, `close`, and `volume`.
Each returns one numerical dataframe row for the named market. These rows may be
compared directly, used in arithmetic, or passed into advanced functions.
""",
        """btc = asset(BTCUSD, 1h)
candle_range = high(btc) - low(btc)
bullish_candle = close(btc) > open(btc)

entry = bullish_candle & (candle_range > 0)""",
        "OHLCV functions return numerical rows, not trading instructions.",
        3,
    ),
    _chapter(
        "indicators",
        "Market data",
        "Built-in Indicators",
        """
Built-in indicators are addressed directly: `sma`, `ema`, `rsi`, the four
Bollinger rows, and the MACD line, signal, and histogram. `sma`, `ema`, `rsi`,
and Bollinger rows default to lookback 14 when omitted. MACD rows use the
engine's established configuration.

Aliases such as `bb_upper`, `bollinger_upper`, `macd_line`, and `macd_signal`
are accepted. The reference lists the canonical names and aliases.
""",
        """btc = asset(BTCUSD, 1h)
rsi14 = rsi(btc)            # default 14
fast = ema(btc, 9)
slow = ema(btc, 21)
upper = bb_upper(btc, 20)
macd_positive = macd_line(btc) > macd_signal(btc)

entry = cross_above(fast, slow) & macd_positive""",
        "Indicators create numerical rows; the strategy still needs explicit comparisons and actions.",
        5,
    ),
    _chapter(
        "arithmetic",
        "Market data",
        "Arithmetic and Calculated Rows",
        """
Use `+`, `-`, `*`, and `/` to combine numerical rows and numbers. Parentheses
control order. `abs(value)` returns the absolute value. The resulting expression
can be compared or passed to a later advanced function.

Arithmetic is translated to the established expression format; it is not Python
numerical execution.
""",
        """btc = asset(BTCUSD, 1h)
midpoint = (high(btc) + low(btc)) / 2
body = abs(close(btc) - open(btc))
large_body = body > (high(btc) - low(btc)) * 0.6

entry = large_body & (close(btc) > midpoint)""",
        "Calculated rows remain deterministic numerical expressions available to comparisons and features.",
        4,
    ),
    _chapter(
        "comparisons",
        "Conditions",
        "Comparisons",
        """
Comparisons turn numerical values into booleans. Supported operators are `>`,
`>=`, `<`, `<=`, `==`, and `!=`. Compare a row with a number, another row, a
calculated expression, or a valid runtime value.

Write chained ranges as two named conditions rather than `20 < rsi_value < 40`.
This keeps each boolean visible in the compiled audit.
""",
        """btc = asset(BTCUSD, 1h)
r = rsi(btc)
above_20 = r > 20
below_40 = r < 40
in_range = above_20 & below_40

entry = in_range""",
        "Every comparison becomes one auditable comparison class in the existing DSL.",
        4,
    ),
    _chapter(
        "crosses",
        "Conditions",
        "Crosses and Edges",
        """
`cross_above(a, b)` is true only when `a > b` becomes true after not being true.
`cross_below(a, b)` does the opposite. They accept rows or numerical thresholds.

`edge(condition)` applies the existing cross behavior to an ordinary condition
or group. Use a direct cross when two numerical series cross; use `edge` when a
larger boolean setup should fire only on its transition.
""",
        """btc = asset(BTCUSD, 1h)
r = rsi(btc)
recovery = cross_above(r, 30)
trend = close(btc) > sma(btc, 100)

entry = edge(recovery & trend)""",
        "Cross functions describe a numerical crossing; edge describes the transition of a whole boolean rule.",
        4,
    ),
    _chapter(
        "boolean_logic",
        "Conditions",
        "AND, OR, and NOT",
        """
Combine conditions with `&` for AND and `|` for OR. Parentheses make grouping
explicit. The words `and` and `or` are also accepted. Negate a condition with
`~condition` or `not condition`.

LiteScript converts nested logic into the old DSL's OR-of-AND groups. This
preserves exact truth-table meaning without string-built class clauses.
""",
        """btc = asset(BTCUSD, 1h)
r = rsi(btc)
trend = close(btc) > sma(btc, 100)
recovery = cross_above(r, 30)
not_overheated = ~(r > 75)

entry = (trend & recovery) | not_overheated""",
        "Use parentheses whenever AND and OR appear together so the intended truth table is obvious.",
        5,
    ),
    _chapter(
        "time_logic",
        "Conditions",
        "Recent Events, Counts, Switches, and Tolerance",
        """
`recent(condition, bars=N)` requires the condition at least once in a past
window. `occurred` and `count_true` are aliases. Set `minimum`, `count`, `start`,
or `mode=min|max|exact` for precise window counts. `switch(condition)` uses the
existing switch semantics. `tolerate(condition, bars=N)` applies the current
comparison lookback tolerance to all comparisons inside the condition.

These are action-clause modifiers. They do not create hidden mutable state.
""",
        """btc = asset(BTCUSD, 1h)
r = rsi(btc)
was_low = tolerate(r < 30, bars=2)
recovered = r > 35

entry = switch(recent(was_low, bars=5, minimum=1) & recovered)""",
        "Window modifiers map directly to the existing deterministic action-clause grammar.",
        6,
    ),
    _chapter(
        "actions",
        "Strategy rules",
        "Entry, Pause, Exit, and Active Actions",
        """
Assign dataframe conditions to `entry`, `pause`, and `exit`. More than one
assignment to the same action creates alternatives. `pause` prevents the setup
from acting while its condition is true; `exit` requests the established exit
path.

`active_buy` (aliases `scale_in` and `buy_more`) and `active_exit` (alias
`scale_out`) operate on runtime state while a setup is active. Runtime conditions
are explained in their own section.
""",
        """btc = asset(BTCUSD, 1h)
fast = ema(btc, 20)
slow = ema(btc, 50)

entry = cross_above(fast, slow)
pause = rsi(btc) > 80
exit = cross_below(fast, slow)""",
        "Action names connect booleans to existing engine behavior; they do not themselves calculate indicators.",
        5,
    ),
    _chapter(
        "strategy_config",
        "Strategy rules",
        "Direction, Execution, and Setup Limits",
        """
Set `direction` to `long` or `short`. Set `execution` to a direct close row;
otherwise LiteScript infers the first relevant market close. Name the strategy
with `name`, `strategy`, or `strategy_id`.

`max_trades_per_setup` limits entries associated with one setup. It is not a
global lifetime trade quota. You may place several settings together in
`config(name=..., direction=..., execution=..., max_trades_per_setup=...)`.
""",
        """btc = asset(BTCUSD, 1h)
entry = cross_below(ema(btc, 20), ema(btc, 50))

name = "educational_short_cross"
direction = short
execution = close(btc)
max_trades_per_setup = 1""",
        "Explicit execution and direction remove avoidable ambiguity from the compiled strategy.",
        4,
    ),
    _chapter(
        "risk",
        "Strategy rules",
        "Risk Settings and Trailing Logic",
        """
Top-level aliases `sl`/`stop_loss` and `tp`/`take_profit` accept percentage
values. The existing engine also accepts `max_drawdown`, `max_daily_loss`,
`max_weekly_loss`, and `max_monthly_loss` through the same translation layer.

Use `trailing(activate=..., lock=..., hard_tp=...)` for the established trailing
take-profit object. `hard_tp` is optional. These settings model simulation rules;
they do not guarantee fills or outcomes.
""",
        """btc = asset(BTCUSD, 1h)
entry = cross_above(ema(btc, 20), ema(btc, 50))

sl = 4%
tp = 8%
trailing_tp = trailing(activate=3%, lock=1%, hard_tp=10%)""",
        "LiteScript shortens risk configuration but preserves the current engine's exact meaning and limitations.",
        5,
    ),
    _chapter(
        "advanced_features",
        "Advanced features",
        "Calling Any Advanced Feature",
        """
Any named function not reserved by LiteScript becomes an advanced feature call.
Assign it to a name and provide the established parameters as named arguments.
LiteScript creates the correctly prefixed dataframe column automatically from
the referenced market rows.

Named arguments preserve the complete current feature API and allow newly
registered feature functions without adding bespoke parser syntax. Common calls
also support convenient positional inputs; named inputs are clearest and safest.
Use the searchable reference for every signature.
""",
        """btc = asset(BTCUSD, 1h)
atr14 = atr(high=high(btc), low=low(btc), close=close(btc), lookback=14)
vol_rank = rolling_percentile(source=atr14, lookback=250)
quiet = vol_rank < 30

entry = quiet""",
        "Named feature calls are the extensibility layer: new engine functions remain available without changing strategy syntax.",
        6,
    ),
    _chapter(
        "feature_dependencies",
        "Advanced features",
        "Feature Dependencies and Output Names",
        """
Declare source features before features that consume them. LiteScript preserves
declaration order; the existing feature compiler then groups independent A/B/C
dependency layers as before. The assigned name becomes the final portion of the
generated column name.

Normally the market prefix is inferred from input rows. For a deliberately raw
or cross-market call, pass `output_column="1h_BTC-USD_my_name"` explicitly.
Names must be unique inside one script.
""",
        """btc = asset(BTCUSD, 1h)
atr14 = atr(high=high(btc), low=low(btc), close=close(btc), lookback=14)
distance = normalized_distance(
    source=close(btc),
    reference=sma(btc, 100),
    normalizer=atr14,
)
far_above = distance > 2
entry = far_above""",
        "Dependencies are visible in ordinary names and are still resolved by the established feature compiler.",
        5,
    ),
    _chapter(
        "price_structure",
        "Advanced features",
        "Pivots, Trendlines, Channels, Levels, and Gaps",
        """
Price structure is built as a transparent pipeline. A pivot function produces
sparse confirmed points; filters select structural sequences; fitting functions
turn those points into numerical lines; comparisons decide how price relates to
them. The same pattern applies to clusters, support/resistance zones, ranges,
and fair-value-gap boundaries.

No function silently declares a trade. Each stage returns a numerical row that
can be inspected or reused. Search the reference for `pivot_price`,
`trend_points`, `fit_trendline`, `fit_trend_channel`, `cluster_points`,
`support_zone`, `three_bar_gap_size`, and related measurements.
""",
        """btc = asset(BTCUSD, 1h)
pivots = pivot_price(source=low(btc), direction=low, left_bars=5, right_bars=3)
higher_lows = trend_points(
    points=pivots, direction=up, min_points=5, min_trend_duration=30
)
support = fit_trendline(
    points=higher_lows, method=robust_regression,
    min_points=5, max_points=5, output=price
)

entry = (support > 0) & cross_above(close(btc), support)""",
        "Complex visual observations become inspectable pipelines of numerical rows followed by ordinary comparisons.",
        7,
    ),
    _chapter(
        "events_adaptation",
        "Advanced features",
        "Events, Memory, and Adaptive Values",
        """
`event_pulse` converts a state change or threshold event into a one-bar pulse.
`event_count` opens a counting episode at a start pulse, counts chosen events,
and closes at an end pulse. Its outputs can expose the completed total, held
last total, running count, active flag, or duration. `event_window_extreme`
remembers a high or low between event boundaries, while `event_projection`
extends a remembered value or line.

Later rolling statistics, transforms, and comparisons may consume these rows.
That is how an adaptive rule can use historical completed episodes without
changing code or accessing future observations.
""",
        """btc = asset(BTCUSD, 1h)
state = structure_state(pivot_highs=high(btc), pivot_lows=low(btc))
start = event_pulse(source=state, mode=enter_state, value=1)
end = event_pulse(source=state, mode=exit_state, value=1)
event = event_pulse(source=low(btc), mode=becomes_finite)

completed_count = event_count(
    event=event, start_event=start, end_event=end, output=held
)
average_count = rolling_mean(source=completed_count, lookback=10)
entry = average_count > 0""",
        "Adaptive rows remember only information available from completed or currently observed events.",
        7,
    ),
    _chapter(
        "row_tools",
        "Advanced features",
        "Lag, Rolling Windows, Kalman Rows, and Raw Columns",
        """
`lag(row, bars)` references one fixed historical offset. `window(row, start=...,
end=..., operation=...)` creates the established history-window expression.
`kalman(row)` selects the engine's existing Kalman-derived column for a direct
source column. `column("exact_column_name")` addresses a dataframe column
directly. `field("exact legacy expression")` addresses an exact old expression.

Use direct columns only when a normal market, indicator, or named feature cannot
express the source more clearly.
""",
        """btc = asset(BTCUSD, 1h)
price = close(btc)
yesterday = lag(price, 1)
past_mean = window(price, start=1, end=20, operation=mean)
smoothed = kalman(price)

entry = (price > yesterday) & (smoothed > past_mean)""",
        "History helpers expose the old DSL's causal row syntax without making users write string suffixes.",
        5,
    ),
    _chapter(
        "runtime",
        "Active trades",
        "Runtime State and Active Conditions",
        """
Runtime fields describe the simulation state rather than market dataframe rows.
Use `rt.equity`, `rt.cash`, `rt.used_margin`, `rt.free_margin`, `rt.margin_level`,
`rt.open_trades`, `rt.open_pnl`, `rt.realized_pnl`, `rt.avg_entry_price`,
`rt.bars_since_setup_entry`, `rt.setup_active`, and `rt.setup_entry_index`.

Comparisons containing runtime fields belong to `active_buy` or `active_exit`.
They compile to `active_conditions`, not ordinary dataframe comparisons.
""",
        """btc = asset(BTCUSD, 1h)
price = close(btc)
entry = cross_above(rsi(btc), 30)

active_buy = all_of(
    rt.setup_active == true,
    rt.bars_since_setup_entry <= 100,
    price <= rt.avg_entry_price - 100,
)
active_exit = rt.open_pnl < -500""",
        "Runtime state is evaluated by the active-trade engine and remains separate from historical feature rows.",
        6,
    ),
    _chapter(
        "portfolio_books",
        "Portfolios",
        "Markets and Books",
        """
A portfolio script begins with named markets and named books. `book(market)`
creates one position/accounting book tied to that market. Multiple books may use
the same market when rules need separate state.

Portfolio objects are emitted only when the script contains books, portfolio
state, order groups, or order rules. Ordinary single-strategy scripts stay on
the compact existing path.
""",
        """gold = asset(gold, 1h)
btc = asset(btcusd, 1h)

gold_book = book(gold)
btc_book = book(btc)

entry = close(gold) > sma(gold, 100)
execution = close(gold)""",
        "A book gives portfolio state and orders a stable target without changing how market rows are calculated.",
        5,
    ),
    _chapter(
        "portfolio_state",
        "Portfolios",
        "Portfolio State Functions",
        """
Portfolio state functions measure equity, cash, exposure, positions, book
history, and order-group progress. Assign each function to a name before using
it in another state calculation or order condition. Calls with no market-column
inputs are automatically placed in `portfolio.state_features`.

The complete searchable reference includes every state function: equity/cash,
gross and net exposure, position quantity and weight, P&L, bars and entries,
time exposure, calibration exposure, every order-group statistic, and the
state transforms `constant`, `multiply`, `linear_transform`, and `clip`.
""",
        """gold = asset(gold, 1h)
gold_book = book(gold)
weight = position_weight(book=gold_book)
scaled = linear_transform(source=weight, factor=1.5, offset=0)
bounded = clip(source=scaled, minimum=0, maximum=0.8)

entry = close(gold) > sma(gold, 100)""",
        "State features run in written order and let later portfolio decisions depend on earlier measured state.",
        7,
    ),
    _chapter(
        "sizes",
        "Portfolios",
        "Order Size Constructors",
        """
Order and ladder sizes are explicit typed constructors. Available forms are
`activation_equity(percent)`, `activation_fraction(value)`, `equity(percent)`,
`equity_fraction(value)`, `state_equity_pct(state)`,
`state_equity_fraction(state)`, `fixed_notional(value)`, and `fixed_qty(value)`.

Percentage constructors use values such as `2%`. Fraction constructors use
decimal fractions such as `0.02`. State-based forms read a previously declared
state name.
""",
        """# Examples used inside ladder(...) or order(...)
# size=activation_equity(2%)
# size=equity(10%)
# size=state_equity_fraction(dynamic_target)
# size=fixed_notional(1000)
# size=fixed_qty(0.05)

btc = asset(btcusd, 1h)
entry = close(btc) > sma(btc, 100)""",
        "Typed size constructors prevent percentages, fractions, quantities, and notional values from being confused.",
        5,
    ),
    _chapter(
        "ladders",
        "Portfolios",
        "Price Ladders",
        """
`ladder(...)` creates a named order group across an upper and lower price. It
requires a book, an activation condition, upper/lower numerical rows, order
count, side, and size. Optional spacing defaults to linear; optional `sl` and
`tp` become the group's risk settings.

The assigned name is the group identifier consumed by order-group state
functions. Activation conditions use ordinary market comparisons; optional
`state=` adds portfolio-state gates.
""",
        """gold = asset(gold, 1h)
gold_book = book(gold)
zone_low = rolling_min(source=low(gold), lookback=20)
zone_high = rolling_mean(source=low(gold), lookback=20)
touch = close(gold) <= zone_high
entry = touch

gold_ladder = ladder(
    book=gold_book, activate=edge(touch),
    upper=zone_high, lower=zone_low,
    orders=10, side=buy,
    size=activation_equity(2%),
)""",
        "A ladder is one named order group whose child-order progress can be measured by later state functions.",
        7,
    ),
    _chapter(
        "orders",
        "Portfolios",
        "Dependent Orders",
        """
`order(...)` creates an order rule. Supply `book`, `action`, an optional `side`,
and a typed `size` for transactional actions. `signal=` accepts market boolean
logic; `state=` or `when=` accepts portfolio/runtime logic. Triggers include
`on_true_edge`, `every_bar`, and `every_n_bars`; `repeat_every_bars` controls
explicit repetition.

Actions include `open`, `add`, `reduce`, `close`, `close_all`, and
`target_position`. Market and limit order types are supported; limit rules may
provide `limit_price`. Optional `sl` and `tp` attach current risk fields.
""",
        """gold = asset(gold, 1h)
btc = asset(btcusd, 1h)
gold_book = book(gold)
btc_book = book(btc)
entry = close(gold) > sma(gold, 100)

gold_filled = order_group_complete(group=gold_ladder)
hedge = order(
    state=gold_filled == 1,
    book=btc_book,
    action=target_position,
    side=long,
    size=equity(10%),
    trigger=on_true_edge,
)""",
        "Order rules make dependencies between market signals, portfolio state, and actions explicit.",
        7,
    ),
    _chapter(
        "constraints",
        "Portfolios",
        "Portfolio Constraints",
        """
Use `portfolio_constraints = constraints(...)` to pass established portfolio
constraint fields. The translator defaults to `max_gross_exposure_pct=100` and
`insufficient_equity=strict`; explicit values override defaults.

Constraint names are deliberately forwarded rather than reimplemented, so the
existing portfolio validator remains the authority and future supported fields
remain representable.
""",
        """btc = asset(btcusd, 1h)
btc_book = book(btc)
entry = close(btc) > sma(btc, 100)

portfolio_constraints = constraints(
    max_gross_exposure_pct=80,
    insufficient_equity=strict,
)""",
        "Constraints are translated to the existing portfolio object and enforced by the existing engine.",
        4,
    ),
    _chapter(
        "compatibility",
        "Compatibility",
        "Raw Features and Exact Legacy Compatibility",
        """
`raw_feature("existing feature expression")` stores one exact old feature
expression under the assigned output name. `legacy({...})` merges an exact
existing Quant Script dictionary last. The merge can preserve obscure current
fields and future fields that have not yet received concise syntax.

These are escape hatches, not the recommended starting point. They formally
ensure that using LiteScript never removes access to the old DSL's expressivity
and never creates another execution engine.
""",
        """btc = asset(btcusd, 1h)
entry = close(btc) > sma(btc, 100)

# Exact old fields can be merged when necessary:
legacy({
    "strategy_id": "legacy_compatible",
    "future_engine_field": {"kept": true},
})""",
        "The exact merge is the lossless compatibility path; ordinary scripts should prefer typed LiteScript names.",
        5,
    ),
    _chapter(
        "errors",
        "Compatibility",
        "Errors and Debugging",
        """
LiteScript reports syntax errors with a line and column. Common causes are using
a name before declaring it, passing an unsupported interval, omitting a required
book or size, supplying a runtime condition to a market action, or asking the
compiler to infer a feature market when no input row identifies one.

Use **Compile preview** to inspect translation without fetching data. Use
`validate=True`—the editor does this automatically—to run the established DSL
contract validator. Compilation success proves structural compatibility, not
that market data exists or that a rule generates trades.
""",
        """# Debug from top to bottom:
btc = asset(BTCUSD, 1h)
r = rsi(btc)
condition = r < 30
entry = condition
execution = close(btc)""",
        "Compile first, inspect the exact translation, then distinguish data, signal, and simulation failures.",
        5,
    ),
    _chapter(
        "complete_single",
        "Complete examples",
        "Complete Single-Market Example",
        """
This example combines named markets, indicators, arithmetic-free conditions,
event timing, explicit action rules, and risk settings. Every line can be
inspected in the compiled Quant Script.
""",
        """btc = asset(BTCUSD, 1h)
fast = ema(btc, 20)
slow = ema(btc, 50)
r = rsi(btc, 14)

trend_started = cross_above(fast, slow)
recent_recovery = recent(cross_above(r, 30), bars=10)
entry = trend_started & recent_recovery
exit = cross_below(fast, slow)

name = "litescript_single_market_example"
direction = long
execution = close(btc)
stop_loss = 4%
take_profit = 8%
max_trades_per_setup = 1""",
        "A complete readable script is still only a deterministic historical simulation definition.",
        5,
    ),
    _chapter(
        "complete_portfolio",
        "Complete examples",
        "Complete Multi-Asset Example",
        """
This example demonstrates the full translation path: numerical features,
conditions, books, a ladder group, state derived from that group, and an order
on another asset. It exists to teach language mechanics, not to recommend a
portfolio or claim useful historical behavior.
""",
        """gold = asset(gold, 1h)
btc = asset(btcusd, 1h)
gold_book = book(gold)
btc_book = book(btc)

zone_low = rolling_min(source=low(gold), lookback=30)
zone_high = rolling_mean(source=low(gold), lookback=30)
zone_touch = close(gold) <= zone_high
entry = zone_touch
execution = close(gold)

gold_ladder = ladder(
    book=gold_book, activate=edge(zone_touch),
    upper=zone_high, lower=zone_low,
    orders=10, side=buy, size=activation_equity(2%),
)
gold_ladder_complete = order_group_complete(group=gold_ladder)
btc_hedge = order(
    state=gold_ladder_complete == 1,
    book=btc_book, action=target_position,
    side=long, size=equity(10%), trigger=on_true_edge,
)""",
        "LiteScript keeps cross-asset dependencies readable while compiling to the established portfolio schema.",
        7,
    ),
    _chapter(
        "reference_guide",
        "Reference",
        "How to Use the Complete Reference",
        """
The sidebar search covers language statements, market rows, indicators,
condition helpers, risk/configuration forms, history tools, runtime fields,
portfolio constructors, every registered price-action feature, and every
portfolio-state function.

Search by function name, input, or concept. Each result gives the LiteScript
signature, its output or effect, and a short use note. Advanced function
signatures remain aligned with the engine registry; the automated course test
fails if a registered feature is missing.
""",
        """# Search examples:
# trendline
# event_count
# order group
# volatility
# runtime equity
# rolling percentile

btc = asset(BTCUSD, 1h)
entry = close(btc) > 0""",
        "The course teaches the path; the reference is the authoritative lookup while writing real scripts.",
        3,
    ),
]


def _reference(name: str, kind: str, signature: str, description: str, usage: str) -> dict:
    return {
        "name": name,
        "kind": kind,
        "signature": signature,
        "description": description,
        "usage": usage,
    }


LANGUAGE_REFERENCE_ENTRIES = [
    _reference("assignment", "Language", "name = value", "Gives a market, row, feature, condition, book, state value, or order a reusable name.", "Names are evaluated from top to bottom and must be declared before use."),
    _reference("comment", "Language", "# explanation", "Ignores the remainder of the line.", "Use comments to record intent; they do not enter the compiled DSL."),
    _reference("asset", "Market", "asset(ticker, interval=None)", "Creates an asset or a reusable asset-and-interval market.", "Built-in aliases include btcusd, ethusd, gold, and xauusd. Passing two arguments creates a Market."),
    _reference("market", "Market", "market(ticker, interval)", "Explicit alias for a reusable market.", "Equivalent to asset(ticker, interval)."),
    *[
        _reference(name, "OHLCV", f"{name}(market)", f"Returns the market's {name} dataframe row.", "Use it in arithmetic, comparisons, or advanced feature inputs.")
        for name in ("open", "high", "low", "close", "volume")
    ],
    _reference("sma", "Indicator", "sma(market, lookback=14)", "Simple moving average.", "May also be written sma(asset, interval, lookback)."),
    _reference("ema", "Indicator", "ema(market, lookback=14)", "Exponential moving average.", "May also be written ema(asset, interval, lookback)."),
    _reference("rsi", "Indicator", "rsi(market, lookback=14)", "Relative Strength Index row.", "May also be written rsi(asset, interval, lookback)."),
    _reference("bollingerupper", "Indicator", "bollingerupper(market, lookback=14)", "Upper established Bollinger row.", "Aliases: bollinger_upper, bb_upper."),
    _reference("bollingermid", "Indicator", "bollingermid(market, lookback=14)", "Middle established Bollinger row.", "Aliases: bollinger_mid, bb_mid."),
    _reference("bollingerlower", "Indicator", "bollingerlower(market, lookback=14)", "Lower established Bollinger row.", "Aliases: bollinger_lower, bb_lower."),
    _reference("bollingerwidth", "Indicator", "bollingerwidth(market, lookback=14)", "Established Bollinger-width row.", "Aliases: bollinger_width, bb_width."),
    _reference("macdline", "Indicator", "macdline(market)", "Established MACD line row.", "Alias: macd_line."),
    _reference("macdsignal", "Indicator", "macdsignal(market)", "Established MACD signal row.", "Alias: macd_signal."),
    _reference("macdhist", "Indicator", "macdhist(market)", "Established MACD histogram row.", "Alias: macd_hist."),
    _reference("arithmetic", "Expression", "a + b | a - b | a * b | a / b", "Combines numerical rows and numbers.", "Parentheses control evaluation order."),
    _reference("abs", "Expression", "abs(value)", "Returns an absolute-value expression.", "Accepts a numerical row or calculated expression."),
    _reference("comparison", "Condition", "a > b | >= | < | <= | == | !=", "Turns numerical or runtime values into a boolean.", "Chained comparisons must be written as separate named conditions."),
    _reference("cross_above", "Condition", "cross_above(a, b)", "True on the established rising crossing of two numerical values.", "Alias: crosses_above."),
    _reference("cross_below", "Condition", "cross_below(a, b)", "True on the established falling crossing of two numerical values.", "Alias: crosses_below."),
    _reference("all_of", "Condition", "all_of(condition, ...)", "Requires every supplied condition.", "Equivalent to joining the conditions with &. Alias: all."),
    _reference("any_of", "Condition", "any_of(condition, ...)", "Requires at least one supplied condition.", "Equivalent to joining the conditions with |. Alias: any."),
    _reference("not", "Condition", "~condition | not condition", "Negates a boolean rule.", "Nested logic is converted with exact De Morgan behavior."),
    _reference("edge", "Condition modifier", "edge(condition)", "Applies the existing cross/edge modifier to a condition group.", "Alias: once_per_cross."),
    _reference("switch", "Condition modifier", "switch(condition)", "Applies the existing switch modifier to a condition group.", "The modifier is forwarded to the current action grammar."),
    _reference("recent", "Condition modifier", "recent(condition, bars=1, start=0, mode=min, minimum=1)", "Requires a count of true observations in a historical action window.", "Aliases: occurred, count_true. count and at_least alias minimum."),
    _reference("tolerate", "Condition modifier", "tolerate(condition, bars=1)", "Sets lookback_tolerance on comparisons contained by the condition.", "The existing comparison validator remains authoritative."),
    _reference("entry", "Action", "entry = condition", "Adds an entry alternative.", "Multiple entry assignments are preserved as alternatives."),
    _reference("pause", "Action", "pause = condition", "Adds a pause alternative.", "The condition must be based on dataframe comparisons."),
    _reference("exit", "Action", "exit = condition", "Adds an exit alternative.", "Risk exits can exist without an explicit exit assignment."),
    _reference("active_buy", "Active action", "active_buy = runtime_condition", "Adds active-trade buy/scale-in conditions.", "Aliases: scale_in, buy_more."),
    _reference("active_exit", "Active action", "active_exit = runtime_condition", "Adds active-trade exit/scale-out conditions.", "Alias: scale_out."),
    _reference("direction", "Configuration", "direction = long | short", "Sets the established strategy direction.", "Defaults to long when omitted."),
    _reference("execution", "Configuration", "execution = close(market)", "Sets execution_price_col to one direct close column.", "The compiler otherwise infers a relevant close when possible."),
    _reference("max_trades_per_setup", "Configuration", "max_trades_per_setup = integer", "Limits entries associated with one setup.", "This is not a lifetime trade quota."),
    _reference("config", "Configuration", "config(name=..., direction=..., execution=..., sl=..., tp=..., max_trades_per_setup=...)", "Groups top-level configuration values.", "Unknown keys are forwarded as JSON-safe current/future DSL configuration fields."),
    _reference("stop_loss / sl", "Risk", "stop_loss = percent", "Sets stop_loss_pct.", "Percent syntax such as 4% compiles to 4.0."),
    _reference("take_profit / tp", "Risk", "take_profit = percent", "Sets take_profit_pct.", "Percent syntax such as 8% compiles to 8.0."),
    _reference("trailing", "Risk", "trailing(activate=percent, lock=percent, hard_tp=percent optional)", "Creates the current trailing_tp object.", "Assign it to trailing or trailing_tp, or pass it through config."),
    _reference("lag", "History", "lag(row, bars=1)", "Returns the established fixed historical-offset row expression.", "The input must be one direct dataframe column."),
    _reference("window", "History", "window(row, start=1, end=1, operation=mean)", "Returns the established historical-window expression.", "Alias: rolling. The input must be one direct dataframe column."),
    _reference("kalman", "History", "kalman(row)", "References the established Kalman-derived column.", "The input must be one direct dataframe column."),
    _reference("column", "Compatibility", "column('exact_column_name')", "References one exact dataframe column.", "Alias: col."),
    _reference("field", "Compatibility", "field('exact old expression')", "References one exact legacy operand expression.", "Alias: legacy_field; prefer typed rows when possible."),
    _reference("raw_feature", "Compatibility", "name = raw_feature('function(old; syntax)')", "Stores one exact old feature expression under the assigned name.", "The assigned output name is used unless an exact output is supplied through legacy mode."),
    _reference("legacy", "Compatibility", "legacy({ ...existing Quant Script fields... })", "Merges exact existing DSL fields last.", "This is the formal lossless compatibility and future-field escape hatch."),
    _reference("book", "Portfolio", "name = book(market)", "Creates one named portfolio book.", "The source market must first be assigned a name."),
    _reference("ladder", "Portfolio", "name = ladder(book=..., activate=..., upper=..., lower=..., orders=..., side=..., size=..., spacing=linear, state=...)", "Creates a current price_ladder order group.", "Optional sl and tp attach group risk."),
    _reference("order", "Portfolio", "name = order(book=..., action=..., signal=... or state=..., size=..., side=..., order_type=market, trigger=on_true_edge)", "Creates a current portfolio order rule.", "Supports limit_price, repeat_every_bars, sl, tp, close, and close_all semantics."),
    _reference("constraints", "Portfolio", "portfolio_constraints = constraints(key=value, ...)", "Creates current portfolio constraint fields.", "Defaults include max_gross_exposure_pct=100 and insufficient_equity=strict."),
    _reference("activation_equity", "Order size", "activation_equity(percent)", "Sizes each order from activation-time equity percentage.", "Alias: activation_equity_pct."),
    _reference("activation_fraction", "Order size", "activation_fraction(fraction)", "Sizes each order from activation-time equity fraction.", "Alias: activation_equity_fraction."),
    _reference("equity", "Order size", "equity(percent)", "Sizes from current portfolio equity percentage.", "Aliases: portfolio_equity_size, portfolio_equity_pct."),
    _reference("equity_fraction", "Order size", "equity_fraction(fraction)", "Sizes from current portfolio equity fraction.", "Alias: portfolio_equity_fraction."),
    _reference("state_equity_pct", "Order size", "state_equity_pct(state_name)", "Uses a state row as an equity percentage.", "The source must be a previously named state feature."),
    _reference("state_equity_fraction", "Order size", "state_equity_fraction(state_name)", "Uses a state row as an equity fraction.", "The source must be a previously named state feature."),
    _reference("fixed_notional", "Order size", "fixed_notional(number)", "Uses an exact notional size.", "Subject to the existing equity and constraint engine."),
    _reference("fixed_qty", "Order size", "fixed_qty(number)", "Uses an exact quantity.", "Subject to the existing equity and constraint engine."),
]


for runtime_name in sorted(_RUNTIME_NAMES):
    public_name = runtime_name.removeprefix("rt_")
    LANGUAGE_REFERENCE_ENTRIES.append(
        _reference(
            f"rt.{public_name}",
            "Runtime field",
            f"rt.{public_name}",
            f"Current simulation runtime value `{runtime_name}`.",
            "Use it in active_buy, active_exit, or another accepted runtime/state condition.",
        )
    )


def _lite_signature(signature: str) -> str:
    return str(signature).replace(";", ",")


_engine_reference_by_name_kind = {
    (str(entry["name"]), str(entry["kind"])): entry
    for entry in ENGINE_REFERENCE_ENTRIES
}


FEATURE_REFERENCE_ENTRIES = []
for feature_name, registered in sorted(FEATURE_REGISTRY.items()):
    source = _engine_reference_by_name_kind.get((feature_name, "Advanced feature"))
    signature = (
        _lite_signature(source["signature"])
        if source is not None
        else f"{feature_name}(named_inputs...)"
    )
    positional = _FEATURE_POSITIONAL.get(feature_name, ())
    positional_note = (
        f" Convenient positional order: {', '.join(positional)}."
        if positional else ""
    )
    FEATURE_REFERENCE_ENTRIES.append(
        _reference(
            feature_name,
            "Advanced feature",
            f"result = {signature}",
            str(source.get("description") if source else registered.description),
            "Assign the call to a unique name. Pass dataframe rows or earlier named features "
            "as inputs; the assigned result becomes a numerical row for later features or comparisons."
            + positional_note,
        )
    )


STATE_REFERENCE_ENTRIES = []
for state_name in sorted(_STATE_FUNCTIONS):
    source = _engine_reference_by_name_kind.get((state_name, "Portfolio state"))
    if source is None:
        source = next(
            (
                entry for entry in ENGINE_REFERENCE_ENTRIES
                if entry.get("name") == state_name and entry.get("kind") == "Portfolio state"
            ),
            None,
        )
    signature = _lite_signature(source["signature"]) if source else f"{state_name}(named_inputs...)"
    STATE_REFERENCE_ENTRIES.append(
        _reference(
            state_name,
            "Portfolio state",
            f"state_name = {signature}",
            str(source.get("description") if source else "Current portfolio-state calculation."),
            "Assign it before later state calculations or order rules that reference its name. "
            "Calls without dataframe-column inputs compile to portfolio.state_features.",
        )
    )


LITESCRIPT_REFERENCE_ENTRIES = (
    LANGUAGE_REFERENCE_ENTRIES
    + FEATURE_REFERENCE_ENTRIES
    + STATE_REFERENCE_ENTRIES
)


def validate_litescript_education() -> None:
    chapter_ids = [chapter["id"] for chapter in LITESCRIPT_CHAPTERS]
    if len(chapter_ids) != len(set(chapter_ids)):
        raise RuntimeError("LiteScript education contains duplicate chapter IDs.")
    documented_features = {
        entry["name"] for entry in FEATURE_REFERENCE_ENTRIES
        if entry["kind"] == "Advanced feature"
    }
    missing_features = sorted(set(FEATURE_REGISTRY) - documented_features)
    if missing_features:
        raise RuntimeError(
            "LiteScript reference is missing advanced features: "
            + ", ".join(missing_features)
        )
    documented_states = {
        entry["name"] for entry in STATE_REFERENCE_ENTRIES
        if entry["kind"] == "Portfolio state"
    }
    missing_states = sorted(set(_STATE_FUNCTIONS) - documented_states)
    if missing_states:
        raise RuntimeError(
            "LiteScript reference is missing portfolio-state functions: "
            + ", ".join(missing_states)
        )
    canonical_indicators = set(_INDICATORS.values())
    documented_indicators = {
        entry["name"] for entry in LANGUAGE_REFERENCE_ENTRIES
        if entry["kind"] == "Indicator"
    }
    missing_indicators = sorted(canonical_indicators - documented_indicators)
    if missing_indicators:
        raise RuntimeError(
            "LiteScript reference is missing indicators: "
            + ", ".join(missing_indicators)
        )


validate_litescript_education()


__all__ = [
    "DEFAULT_LITESCRIPT",
    "LITESCRIPT_CHAPTERS",
    "LITESCRIPT_REFERENCE_ENTRIES",
    "validate_litescript_education",
]
