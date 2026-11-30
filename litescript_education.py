"""Complete, beginner-first curriculum and reference for PocketQuant LiteScript.

The lesson order follows the useful learning pattern of compact coding courses:
one concept per page, an editable example on every practical page, and a separate
searchable reference.  The content is generated independently from Streamlit so
it can be tested for coverage and reused by another frontend later.
"""

from __future__ import annotations

import re

from education_curriculum import REFERENCE_ENTRIES as ENGINE_REFERENCE_ENTRIES
from price_action_features import FEATURE_REGISTRY
from quant_script import _FEATURE_POSITIONAL, _INDICATORS, _RUNTIME_NAMES, _STATE_FUNCTIONS


DEFAULT_LITESCRIPT = """use BTCUSD, 1h
long when rsi(14) crosses_above 50
risk: stop = 4%, once_per_setup
"""


def _chapter(
    chapter_id: str,
    section: str,
    title: str,
    lesson: str,
    example: str = "",
    takeaway: str = "",
    minutes: int = 4,
    starter: str = "",
) -> dict:
    return {
        "id": chapter_id,
        "section": section,
        "title": title,
        "lesson": lesson.strip(),
        "example": example.strip(),
        "takeaway": takeaway.strip(),
        "minutes": int(minutes),
        "starter": starter.strip(),
    }


LITESCRIPT_CHAPTERS = [
    _chapter(
        "home",
        "Start here",
        "You Already Understand the Idea",
        """
Even with no coding experience, you have likely understood the example below.
That is the point of LiteScript: a script follows roughly the same sequence you
would follow while looking at a chart.

1. **Choose the market and candles.** Here we select Bitcoin and one-hour candles.
2. **Add the tool you want to observe.** Here that tool is RSI with a 14-candle
   lookback. Because it is only used once, it does not need a separate name.
3. **Describe exactly what must happen.** RSI crosses upward through 50.
4. **Tell the simulator what that event means.** It becomes a simulated long
   entry with a 4% stop and one entry per setup.

`use BTCUSD, 1h` establishes a default chart. After that, `rsi(14)`, `close`,
`ema(20)`, and other unqualified chart tools use Bitcoin one-hour data. Any tool
can still override that default, and any value can still receive a name. The
short form removes repetition; it does not remove language functionality.

This four-part pattern appears everywhere in LiteScript—from a first moving-average
test to trendlines, event memory, adaptive rules, and multi-asset portfolios. You
do not have to learn a different mental model every time the observation becomes
more advanced.

Start with the next lessons in order. By the end of **Build Your First SMA Test**,
you will be able to write and run the complete example yourself. The later course
then explains every language tool and every available feature.
""",
        DEFAULT_LITESCRIPT,
        "A complete one-market strategy can take three lines; add names only when they make the observation clearer or reusable.",
        4,
    ),
    _chapter(
        "observation_model",
        "Start here",
        "How a Chart Observation Becomes a Rule",
        """
Imagine that you say: “On the Bitcoin one-hour chart, show me a 20-candle and a
50-candle average. Mark the moment the faster one moves above the slower one, and
simulate a long entry there.” LiteScript simply gives each part a name:

- `btc` is the chart you selected.
- `fast` and `slow` are the two lines you added to that chart.
- `trend_started` is your precise yes/no observation.
- `entry` is the decision derived from that observation.

Names are important because they let the script read like an explanation. Once a
value has a name, every later line can reuse it. A complex strategy is therefore
not one enormous sentence; it is a series of small observations that you can read
and inspect independently.
""",
        """btc = asset(BTCUSD, 1h)
fast = sma(btc, 20)
slow = sma(btc, 50)
trend_started = cross_above(fast, slow)

entry = trend_started
execution = close(btc)""",
        "Names turn a visual idea into small reusable pieces that can be checked one by one.",
        5,
    ),
    _chapter(
        "sma_market",
        "Build your first SMA test",
        "Step 1: Choose the Chart",
        """
Begin by choosing what you want to observe. `asset(BTCUSD, 1h)` means Bitcoin
priced in US dollars, grouped into one-hour candles. We save that chart as `btc`.

The word on the left is your own name. You could call it `bitcoin_hourly`, but a
short clear name is easier to reuse. The function on the right tells LiteScript
which historical data the rest of the script should use.

The final lines keep this page runnable. For now, focus on the first line; the
following lessons will explain and replace every other part.
""",
        """btc = asset(BTCUSD, 1h)
average = sma(btc, 50)
price_above_average = close(btc) > average

entry = price_above_average
execution = close(btc)""",
        "A market name is your reusable chart: one asset combined with one candle interval.",
        4,
    ),
    _chapter(
        "sma_tools",
        "Build your first SMA test",
        "Step 2: Add Two Moving Averages",
        """
Next, add the chart tools you want to compare. `sma` means simple moving average.
The number tells it how many candles to use.

`fast = sma(btc, 20)` creates a line from the most recent 20 one-hour candles.
`slow = sma(btc, 50)` creates another from 50 candles. The names `fast` and `slow`
are not special commands; they are descriptions chosen by you.

At this point no simulated trade has been requested. You have only asked
LiteScript to calculate two observable lines, just as you might add two indicators
to a chart.
""",
        """btc = asset(BTCUSD, 1h)
fast = sma(btc, 20)
slow = sma(btc, 50)

fast_is_above = fast > slow
entry = fast_is_above
execution = close(btc)""",
        "Indicators calculate values; they do not make decisions until you compare them and assign an action.",
        4,
    ),
    _chapter(
        "sma_condition",
        "Build your first SMA test",
        "Step 3: Describe the Exact Moment",
        """
`fast > slow` would remain true on every candle for as long as the fast average
stayed above the slow one. That describes a **state**. Our example instead needs
the single moment when the relationship changes.

`cross_above(fast, slow)` is true only on the candle where `fast` moves from not
being above `slow` to being above it. We name that one-candle event
`trend_started`. For the reverse moment, we use `cross_below` and name it
`trend_ended`.

This distinction matters throughout the language: a comparison tells you what is
true now; a cross tells you when something has just become true.
""",
        """btc = asset(BTCUSD, 1h)
fast = sma(btc, 20)
slow = sma(btc, 50)

trend_started = cross_above(fast, slow)
trend_ended = cross_below(fast, slow)

entry = trend_started
exit = trend_ended
execution = close(btc)""",
        "Use a comparison for a lasting state and a cross for the candle on which that state begins.",
        5,
    ),
    _chapter(
        "sma_actions",
        "Build your first SMA test",
        "Step 4: Turn Events into Simulated Actions",
        """
The observations now exist, but LiteScript still needs to know what role they
play in the simulation.

`entry = trend_started` says that the upward cross is an entry signal.
`exit = trend_ended` says that the downward cross is an exit signal. These lines
do not predict what happens next. They define the historical experiment you want
the simulator to perform.

`direction = long` defines the position direction, while `execution = close(btc)`
selects the price row used by the simulation. Writing both explicitly makes the
script easier to read later.
""",
        """btc = asset(BTCUSD, 1h)
fast = sma(btc, 20)
slow = sma(btc, 50)
trend_started = cross_above(fast, slow)
trend_ended = cross_below(fast, slow)

entry = trend_started
exit = trend_ended
direction = long
execution = close(btc)""",
        "Observations describe the chart; entry and exit assignments give those observations a role in the simulation.",
        5,
    ),
    _chapter(
        "sma_complete",
        "Build your first SMA test",
        "Step 5: Run the Complete Script",
        """
You can now read the whole script from top to bottom in ordinary language:

> Use Bitcoin one-hour candles. Calculate a 20-candle and a 50-candle simple
> moving average. Mark their upward and downward crosses. Simulate a long entry
> on the upward cross and an exit on the downward cross, using the Bitcoin close.

The final two settings add a simulated stop-loss rule and prevent repeated entries
from the same setup. Click **Try it in LiteScript**, then **Run Backtest**. The
result is calculated by PocketQuant's simulation engine. The expandable compiled
view is available for verification, but you do not need to read it to continue
learning LiteScript.

If the simulation loses money, the script has not failed. The first goal is that
the computer repeated the exact historical rules you wrote. Results are historical
simulations and do not imply future behavior.
""",
        DEFAULT_LITESCRIPT,
        "You have written a complete strategy definition: data, tools, conditions, actions, and simulation settings.",
        6,
    ),
    _chapter(
        "sma_blank_build",
        "Build your first SMA test",
        "Checkpoint: Build It from a Blank Editor",
        """
This is the point where reading stops and coding starts. Open the exercise in
the editor. It contains only requirements as comments. Type every executable
line yourself.

Your script must:

1. use BTCUSD one-hour candles;
2. calculate SMA 20 and SMA 50;
3. enter when SMA 20 crosses above SMA 50;
4. exit when SMA 20 crosses below SMA 50;
5. simulate long positions at the BTC close;
6. use a 4% stop and one entry per setup.

Press **Compile preview** after each small group of lines. A compiler error is
part of the exercise: read its line number, fix that line, and compile again.
Run the backtest only after the source is valid. Change SMA 20 to SMA 30 and run
again so you see that your code, not an AI explanation, controls the result.
""",
        DEFAULT_LITESCRIPT,
        "If you can recreate this script and change one rule without copying the solution, you can write a complete basic LiteScript strategy.",
        7,
        starter="""# 1. Choose BTCUSD one-hour candles

# 2. Calculate SMA 20 and SMA 50

# 3. Define the upward entry cross and downward exit cross

# 4. Assign entry, exit, long direction, and execution price

# 5. Add a 4% stop and allow one entry per setup
""",
    ),
    _chapter(
        "execution_model",
        "Build your first SMA test",
        "What Happens When You Press Run",
        """
PocketQuant first reads the script from top to bottom and checks that every name
exists before it is used. It then prepares the historical chart values, calculates
your indicators and features, checks every condition candle by candle, and runs
the simulated actions.

The same script produces the same rules every time. LiteScript does not quietly
rewrite the idea while the backtest is running, and the language model does not
calculate the result. If the script is changed, the new text is visible. If it is
not changed, the definition remains identical.

The compiler then passes a validated internal rule definition to the simulation
engine. You keep working in LiteScript; the internal representation is not a
second language you need to learn.
""",
        """btc = asset(BTCUSD, 1h)
price = close(btc)       # numerical row
average = sma(btc, 50)   # numerical row
above_average = price > average  # boolean row
entry = above_average""",
        "Pressing Run follows a fixed path from your readable rules to one reproducible historical simulation.",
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
An indicator is simply a new chart row calculated from market prices. It does not
carry a built-in opinion and it does not open a simulated trade.

- `sma` averages the latest closing prices equally.
- `ema` gives recent closing prices more weight.
- `rsi` compares smoothed upward and downward changes on a 0-to-100 scale.
- Bollinger functions return the middle average, upper band, lower band, or the
  raw width between both bands.
- MACD functions return the line, signal line, or their difference.

The number after a market is the lookback: `sma(btc, 50)` uses 50 candles. SMA,
EMA, RSI, and Bollinger functions use 14 when you omit it. MACD currently uses
the engine's fixed 12, 26, and 9 periods. Search an indicator in the reference
for its exact calculation, inputs, output, defaults, and aliases.
""",
        """btc = asset(BTCUSD, 1h)
rsi14 = rsi(btc)            # default 14
fast = ema(btc, 9)
slow = ema(btc, 21)
upper = bb_upper(btc, 20)
macd_positive = macd_line(btc) > macd_signal(btc)

entry = cross_above(fast, slow) & macd_positive""",
        "Indicators add measurable rows to your chart; only your later conditions decide what those rows mean in a simulation.",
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

LiteScript converts nested logic into the engine's OR-of-AND groups. This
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
        "Invent New Chart Rows with Features",
        """
Indicators such as SMA and RSI are ready-made chart tools. Features let you go
further. They can measure a candle, find pivots, fit a trendline, remember what
happened between two events, rank volatility, or transform an earlier result.

Every feature follows the same simple pattern:

`new_name = function_name(input_name=value, setting=value)`

The values you give it are called **inputs**. The new numerical row it produces
is the **output**. Save that output under a clear name, then use it in another
feature or compare it with something. A feature still does not make a simulated
trade by itself.

The reference contains every available function. Search its name to see what
each input means and what the output represents.
""",
        """btc = asset(BTCUSD, 1h)
atr14 = atr(high=high(btc), low=low(btc), close=close(btc), lookback=14)
vol_rank = rolling_percentile(source=atr14, lookback=250)
quiet = vol_rank < 30

entry = quiet""",
        "A feature accepts existing rows and settings, then creates one new named row that the rest of your script can use.",
        6,
    ),
    _chapter(
        "reading_feature_calls",
        "Advanced features",
        "How to Read Any Feature Call",
        """
Read a feature call from the inside out. In the example below:

- `high(btc)`, `low(btc)`, and `close(btc)` are the chart rows supplied to ATR.
- `lookback=14` tells the function how many candles its rolling calculation uses.
- `atr14` is the name given to the result.
- `source=atr14` passes that result into the next function.
- `lookback=250` asks the second function to rank today's ATR against a longer
  history.

This is how complex observations stay readable. Each line performs one job and
hands its output to the next line. When a result looks wrong, inspect the pipeline
from the first row onward rather than debugging one giant expression.

Named inputs may appear in any order, but writing them in the order shown by the
reference makes a script easier for another person to follow.
""",
        """btc = asset(BTCUSD, 1h)
atr14 = atr(high=high(btc), low=low(btc), close=close(btc), lookback=14)
atr_rank = rolling_percentile(source=atr14, lookback=250)
unusually_quiet = atr_rank < 20

entry = unusually_quiet
execution = close(btc)""",
        "Follow the chain of names: chart rows go into a function, its output gets a name, and that name can feed the next function.",
        6,
    ),
    _chapter(
        "candle_features",
        "Feature families",
        "Measure Candles and Wicks",
        """
A chart candle is made from open, high, low, and close values. Candle features
turn its visible shape into exact measurements. `candle_range` measures the full
high-to-low distance. `candle_body` measures open-to-close distance. `upper_wick`
and `lower_wick` isolate the two wicks, while `body_to_range` expresses how much
of the full candle is occupied by its body.

Other functions in this family include `close_location`, `candle_overlap`, and
`direction_changes`. They are useful whenever an observation contains words such
as “large body”, “long wick”, “close near the high”, or “overlapping candles”.
The reference gives the exact inputs for each one.
""",
        """btc = asset(BTCUSD, 1h)
body_share = body_to_range(
    open=open(btc), high=high(btc), low=low(btc), close=close(btc)
)
bullish = close(btc) > open(btc)
large_body = body_share > 0.7

entry = bullish & large_body
execution = close(btc)""",
        "Visual candle descriptions become reproducible when their body, range, wick, overlap, and closing location are measured numerically.",
        6,
    ),
    _chapter(
        "statistics_features",
        "Feature families",
        "Rolling Statistics and Volatility",
        """
Rolling functions answer questions relative to recent history. `rolling_mean`,
`rolling_min`, `rolling_max`, `rolling_std`, and `rolling_mad` calculate a measure
over the latest number of candles. `rolling_percentile` asks where the current
value ranks inside that history, from 0 to 100. `zscore` measures how far the
current value is from its recent mean in standard-deviation units.

Volatility can be built transparently: `change` creates a candle-to-candle change,
`rolling_volatility` measures how variable those changes have been, and
`rolling_percentile` places the result in historical context. Because each stage
is named, you can reuse raw volatility, its rank, or both.
""",
        """btc = asset(BTCUSD, 1h)
returns = change(source=close(btc), bars=1, unit=percent)
volatility = rolling_volatility(source=returns, lookback=20)
volatility_rank = rolling_percentile(source=volatility, lookback=500)
quiet_market = volatility_rank < 25

entry = quiet_market
execution = close(btc)""",
        "Rolling statistics describe the current value relative to a stated historical window—never to future candles.",
        6,
    ),
    _chapter(
        "pivot_swing_features",
        "Feature families",
        "Pivots, Swings, and Market Structure",
        """
A human may point at a chart and say “that was a swing low.” LiteScript needs the
rule behind the pointing. `pivot_price` does this with `left_bars` and
`right_bars`: a low pivot must be lower than the chosen number of neighbouring
candles. Because the candles on the right must first exist, the pivot becomes
available only when it has been confirmed.

From confirmed pivots you can measure prominence, age, spacing, swing direction,
swing size, and swing duration. `structure_state` can combine pivot highs and lows
into higher-high/higher-low and lower-high/lower-low states. These are separate
steps so that your exact definition of a meaningful swing remains visible.
""",
        """btc = asset(BTCUSD, 1h)
atr14 = atr(high=high(btc), low=low(btc), close=close(btc), lookback=14)
swing_lows = pivot_price(
    source=low(btc), direction=low, left_bars=5, right_bars=3,
    min_prominence=1, normalizer=atr14, min_separation_bars=3
)
has_confirmed_low = swing_lows > 0

entry = has_confirmed_low
execution = close(btc)""",
        "A pivot is not guessed retrospectively: define how it is confirmed, and remember that it becomes known only after its right-side candles close.",
        7,
    ),
    _chapter(
        "trendline_features",
        "Feature families",
        "Trends, Trendlines, and Channels",
        """
Trendline work is a pipeline rather than one magic command. First create confirmed
pivots. Then `trend_points` keeps only a sequence that satisfies your direction,
minimum point count, duration, and movement rules. Finally `fit_trendline` fits
and extends a line through those points.

The two functions share the active structural sequence. If both use
`min_points=5`, the line becomes available when the fifth qualifying point is
confirmed—not after five additional points. If a point breaks the higher-low or
lower-high sequence, the fitter forgets the old sequence and starts again. Earlier
candles are never rewritten.

The output does not have to be the line price. The same function can return its
slope, percentage change, fit score, point count, age, or state. Related functions
measure touches, errors, violations, and strength. `fit_trend_channel` instead
fits a centre line directly to a source and creates upper and lower boundaries
from a stated width rule.

This mirrors placing a ruler on selected chart points—but every point-selection
and fitting rule is written down.
""",
        """btc = asset(BTCUSD, 1h)
lows = pivot_price(
    source=low(btc), direction=low, left_bars=5, right_bars=3,
    min_prominence=0, min_separation_bars=3
)
higher_lows = trend_points(
    points=lows, direction=up, min_points=5,
    min_trend_duration=30, max_trend_duration=300, min_total_movement=0
)
support_line = fit_trendline(
    points=higher_lows, method=robust_regression,
    min_points=5, max_points=5, max_age=100,
    min_fit_score=0, output=price
)
line_exists = support_line > 0

entry = line_exists & cross_above(close(btc), support_line)
execution = close(btc)""",
        "Choose the points first, fit the line second, and compare price with the resulting numerical line last.",
        7,
    ),
    _chapter(
        "levels_ranges_features",
        "Feature families",
        "Levels, Zones, and Ranges",
        """
A support or resistance area is often a cluster of past prices rather than one
perfect number. `cluster_points`, `price_cluster_level`, `support_zone`, and
`resistance_zone` group confirmed points that fall within your stated tolerance.
They can return a centre price, upper or lower boundary, touch count, or age.

Range functions take another route. `range_upper` and `range_lower` look for a
bounded historical area under width and slope limits. `range_position` then
reports where price sits between its boundaries. Level functions can separately
measure touches, rejections, violations, age, and break distance.

The important habit is to calculate the level itself first. “Near support” is a
later comparison whose tolerance remains under your control.
""",
        """btc = asset(BTCUSD, 1h)
range_top = rolling_max(source=high(btc), lookback=50)
range_bottom = rolling_min(source=low(btc), lookback=50)
position = range_position(
    source=close(btc), upper=range_top, lower=range_bottom
)
near_bottom = position < 0.15

entry = near_bottom
execution = close(btc)""",
        "A level or range is a numerical object; distance, touch, break, and reaction rules are explicit later steps.",
        6,
    ),
    _chapter(
        "gap_features",
        "Feature families",
        "Gaps and Their Life Cycle",
        """
`three_bar_gap_size` measures a bullish or bearish three-candle gap using an
explicit offset. `last_gap_upper` and `last_gap_lower` remember the most recent
valid boundaries, while `gap_age`, `gap_fill_percentage`, and
`active_gap_count` describe what happened after formation.

This separates three questions that are often mixed together: Did a gap form?
Where are its boundaries now? How much of it has subsequently been filled? Your
entry condition can use any combination without asking the gap detector to make
a trading decision.
""",
        """btc = asset(BTCUSD, 1h)
bullish_gap = three_bar_gap_size(
    high=high(btc), low=low(btc), direction=bullish, offset=2
)
gap_formed = bullish_gap > 0

entry = gap_formed
execution = close(btc)""",
        "Treat formation, stored boundaries, age, active count, and fill percentage as separate measurable parts of a gap observation.",
        6,
    ),
    _chapter(
        "distance_path_features",
        "Feature families",
        "Distance, Path, and Movement Quality",
        """
Two price moves can cover the same net distance while taking very different
paths. `path_length` adds the travelled distance, while `movement_efficiency`
compares direct progress with that path. `direction_changes`, `acceleration`,
`recovery_fraction`, and `maximum_excursion` describe other aspects of how a move
developed.

`normalized_distance` measures the gap between a source and reference. Supplying
ATR or another normalizer expresses that gap in comparable units rather than raw
dollars. This is useful when one rule should retain the same meaning across
different price or volatility regimes.
""",
        """btc = asset(BTCUSD, 1h)
atr14 = atr(high=high(btc), low=low(btc), close=close(btc), lookback=14)
average = sma(btc, 100)
distance_in_atr = normalized_distance(
    source=close(btc), reference=average, normalizer=atr14, signed=true
)
far_above = distance_in_atr > 2

entry = far_above
execution = close(btc)""",
        "Normalize distances when the rule should describe comparable movement rather than a fixed raw-price amount.",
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
Some observations need a memory. Imagine keeping a notebook beside a chart. You
write “start” when an uptrend begins, add one tally mark for each confirmed higher
low, and close the page when the uptrend ends.

LiteScript builds that notebook explicitly:

1. First calculate the state you care about, such as `structure_state`.
2. `event_pulse` watches that row and creates a one-candle start or end marker.
   The start and end are not invented by `event_count`; they come from the state
   and rules you selected.
3. A separate event pulse marks the observation to count.
4. `event_count` opens at the start, adds the events, and closes at the end.

Choose `output=completed` to receive the total only on the closing candle,
`held` to keep the latest finished total available, `running` for the current
open count, `active` for 1 while the page is open, or `duration` for its age.
`event_window_extreme` can remember the highest or lowest value inside the same
kind of boundaries, and `event_projection` can continue a stored value or line.

Rolling means and other features can summarize finished episodes. This lets a
rule adapt to what has actually been observed so far without reading future data.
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
        "You define the state, event_pulse marks its boundaries, and memory functions count or store only what became known inside those boundaries.",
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
So far, most names described the chart. Runtime names describe the simulation at
the current candle: how much equity and cash remain, whether a setup is active,
how many simulated trades are open, their average entry price, and their current
profit or loss.

They begin with `rt.` so you can see the difference immediately. For example,
`close(btc)` comes from market data, while `rt.avg_entry_price` exists only after
the simulator has opened a position.

Use runtime comparisons with `active_buy` when an existing setup may add another
entry, or with `active_exit` when current position state should reduce or close
it. The complete reference explains `rt.equity`, `rt.cash`, `rt.used_margin`,
`rt.free_margin`, `rt.margin_level`, `rt.open_trades`, `rt.open_pnl`,
`rt.realized_pnl`, `rt.avg_entry_price`, `rt.bars_since_setup_entry`,
`rt.setup_active`, and `rt.setup_entry_index` one by one.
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
        "Chart rows describe the market; `rt.` rows describe the simulated position and account at the current candle.",
        6,
    ),
    _chapter(
        "portfolio_mental_model",
        "Portfolios",
        "The Four Pieces of a Portfolio Script",
        """
A portfolio script keeps the same four-step thinking you used in the first SMA
lesson, but several markets and positions now share one simulated account.

1. **Markets** provide the chart data for each asset.
2. **Books** keep the position state for each independent part of the portfolio.
3. **State functions** measure the simulated account, exposure, filled orders,
   or another book.
4. **Orders** use chart conditions and portfolio state to open, add, reduce,
   close, or target a position.

This separation lets one asset depend on another without hiding the dependency.
For example, a BTC order can explicitly wait until a named gold ladder is fully
filled. The market observation, gold book, completion measurement, and BTC order
remain four readable objects.
""",
        """gold = asset(gold, 1h)
btc = asset(btcusd, 1h)
gold_book = book(gold)
btc_book = book(btc)

gold_condition = close(gold) > sma(gold, 100)
entry = gold_condition
execution = close(gold)""",
        "Portfolio logic stays readable when markets, position books, state measurements, and orders each have separate names.",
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
`validate=True`—the editor does this automatically—to run the established rule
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
read directly in the LiteScript source.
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
        "Every LiteScript Feature",
        """
You do not need to know a function's name before you can find it. This page
shows the complete LiteScript catalogue, grouped by what each tool does. Read
the names and short explanations, then expand any feature to see its exact
syntax, inputs, behavior, and a LiteScript example.

The search field is optional. It only shortens the visible list when you
already know a word such as `trendline`, `volatility`, `wick`, `event`, or
`exposure`. Clearing search restores the complete catalogue.

Each result contains:

- the exact LiteScript spelling;
- the inputs in the order they are normally written;
- defaults and optional values;
- what each recognized input means;
- what the function returns or changes; and
- aliases or special restrictions where they exist.

Read a signature such as `sma(market, lookback=14)` this way: `market` is required;
`lookback` may be supplied, but otherwise 14 is used. A word such as `optional`
may be omitted. Choices separated by `|` show the accepted options.

The catalogue includes language statements, raw market rows, every indicator,
condition and history helper, every registered feature, every runtime field,
portfolio tools, order sizes, and every portfolio-state function. Automated
coverage checks fail if an engine feature is absent from this reference.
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
        "Learn the four-step pattern; use the reference for exact names, inputs, defaults, outputs, and less common tools.",
        4,
    ),
]

# The internal compatibility bridge remains implemented by the compiler, but it
# is not part of the user curriculum. Users learn one language: LiteScript.
LITESCRIPT_CHAPTERS = [
    chapter for chapter in LITESCRIPT_CHAPTERS
    if chapter["id"] != "compatibility"
]


def _reference(
    name: str,
    kind: str,
    signature: str,
    description: str,
    usage: str,
    *,
    category: str | None = None,
    example: str | None = None,
) -> dict:
    return {
        "name": name,
        "kind": kind,
        "category": category or kind,
        "signature": signature,
        "description": description,
        "usage": usage,
        "example": example or signature,
    }


LANGUAGE_REFERENCE_ENTRIES = [
    _reference("assignment", "Language", "name = value", "Gives a market, row, feature, condition, book, state value, or order a reusable name.", "Names are evaluated from top to bottom and must be declared before use."),
    _reference("comment", "Language", "# explanation", "Ignores the remainder of the line.", "Use comments to record intent; they do not enter the compiled DSL."),
    _reference("use", "Market", "use TICKER, interval [as alias]", "Establishes the default asset and candle interval for every unqualified chart value that follows.", "Write `use BTCUSD, 1h` for the shortest form or `use BTCUSD, 1h as btc` when the market will also be referenced by name. A later function may override the default explicitly."),
    _reference("compact action", "Action", "long when condition | short when condition | exit when condition", "Turns a direct condition into an entry or exit without requiring separate condition, direction, and execution declarations.", "The default market close is used for execution. `entry when` and `pause when` are also accepted. Named `entry = condition` syntax remains available."),
    _reference("compact risk", "Risk", "risk: stop = 4%, once_per_setup", "Groups common risk and setup controls on one readable line.", "`stop`, `take`, `max_drawdown`, and periodic loss limits map to the established risk fields. `once_per_setup` maps to one allowed entry for each setup."),
    _reference("asset", "Market", "asset(ticker, interval=None)", "Creates an asset or a reusable asset-and-interval market.", "Built-in aliases include btcusd, ethusd, gold, and xauusd. Passing two arguments creates a Market."),
    _reference("market", "Market", "market(ticker, interval)", "Explicit alias for a reusable market.", "Equivalent to asset(ticker, interval)."),
    *[
        _reference(name, "OHLCV", f"{name} | {name}() | {name}(market)", f"Returns the market's {name} dataframe row.", "Inside a compact condition, the bare name uses the default market. Empty parentheses also use the default market, including inside advanced feature calls. Passing a market overrides it.")
        for name in ("open", "high", "low", "close", "volume")
    ],
    _reference("sma", "Indicator", "sma(lookback=14) | sma(lookback, asset, interval) | sma(market, lookback)", "Calculates the arithmetic mean of the market's latest closing prices over the selected number of candles.", "**Inputs:** With `use`, only the optional lookback is needed: `sma(20)`. `sma(20, BTCUSD, 1min)` overrides the default locally. The established named-market form `sma(btc, 20)` remains valid. **Output:** one moving-average price on each candle after enough history exists."),
    _reference("ema", "Indicator", "ema(lookback=14) | ema(lookback, asset, interval) | ema(market, lookback)", "Calculates a moving average that gives more weight to recent closing prices than older ones.", "**Inputs:** With `use`, only the optional lookback is needed: `ema(20)`. `ema(20, BTCUSD, 1min)` overrides the default locally. The named-market form remains valid. **Output:** one exponential-average price per candle."),
    _reference("rsi", "Indicator", "rsi(lookback=14) | rsi(lookback, asset, interval) | rsi(market, lookback)", "Compares smoothed upward and downward closing-price changes and returns a value from 0 to 100.", "**Inputs:** With `use`, write `rsi` for RSI-14 in a compact condition or `rsi(20)` for another lookback. `rsi(14, BTCUSD, 1min)` overrides the default; `rsi(btc, 14)` preserves the named-market form. **Output:** one RSI value per candle."),
    _reference("bollingerupper", "Indicator", "bollingerupper(market, lookback=14)", "Returns the rolling closing-price mean plus two rolling standard deviations.", "**Inputs:** `market` and a `lookback` that defaults to 14. **Output:** the upper band price. Aliases: `bollinger_upper`, `bb_upper`."),
    _reference("bollingermid", "Indicator", "bollingermid(market, lookback=14)", "Returns the rolling mean used as the centre of the Bollinger bands.", "**Inputs:** `market` and a `lookback` that defaults to 14. **Output:** the middle-band price. Aliases: `bollinger_mid`, `bb_mid`."),
    _reference("bollingerlower", "Indicator", "bollingerlower(market, lookback=14)", "Returns the rolling closing-price mean minus two rolling standard deviations.", "**Inputs:** `market` and a `lookback` that defaults to 14. **Output:** the lower-band price. Aliases: `bollinger_lower`, `bb_lower`."),
    _reference("bollingerwidth", "Indicator", "bollingerwidth(market, lookback=14)", "Measures the raw price distance between the upper and lower Bollinger bands.", "**Inputs:** `market` and a `lookback` that defaults to 14. **Output:** upper band minus lower band in price units. Aliases: `bollinger_width`, `bb_width`."),
    _reference("macdline", "Indicator", "macdline(market)", "Returns the difference between the established 12-candle and 26-candle exponential moving averages.", "**Input:** one market. **Output:** the MACD line. Its periods are currently fixed by the engine. Alias: `macd_line`."),
    _reference("macdsignal", "Indicator", "macdsignal(market)", "Returns the established 9-candle exponential average of the MACD line.", "**Input:** one market. **Output:** the MACD signal line. Its periods are currently fixed by the engine. Alias: `macd_signal`."),
    _reference("macdhist", "Indicator", "macdhist(market)", "Returns the distance between the MACD line and its signal line.", "**Input:** one market. **Output:** `macdline - macdsignal`; positive and negative values show which line is higher. Alias: `macd_hist`."),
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
    _reference("risk_per_trade", "Risk", "risk: risk_per_trade = 0.5%", "Caps the modeled loss budget used to size each entry as a percentage of current equity.", "A stop distance still defines risk per unit. This setting controls the risk budget, while max_position_size independently caps notional exposure."),
    _reference("max_position_size", "Risk", "risk: max_position_size = 10%", "Caps each entry's modeled notional size as a percentage of current equity.", "This prevents a very tight stop from producing an extreme quantity. It does not guarantee a live fill or bound gap losses."),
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


def _named_lite_signature(function_name: str, signature: str) -> str:
    """Turn grouped engine signatures into one exact LiteScript function call."""

    readable = _lite_signature(signature)
    open_index = readable.find("(")
    close_index = readable.rfind(")")
    if open_index < 0 or close_index < open_index:
        return f"{function_name}(named_inputs...)"
    return f"{function_name}{readable[open_index:close_index + 1]}"


_PARAMETER_HELP = {
    "source": "the numerical row this function examines",
    "reference": "the row or value used as the comparison baseline",
    "open": "the candle opening-price row",
    "high": "the candle high-price row",
    "low": "the candle low-price row",
    "close": "the candle closing-price row",
    "lookback": "how many completed candles are included in the rolling calculation",
    "bars": "a candle count or historical offset",
    "left_bars": "candles to the left that a pivot must exceed",
    "right_bars": "candles that must close on the right before a pivot is confirmed",
    "direction": "which direction, side, or crossing the function should measure",
    "normalizer": "an optional scale such as ATR that converts raw distance into comparable units",
    "points": "a sparse row of previously detected prices or structural points",
    "pivots": "a sparse row created by a pivot-detection feature",
    "pivot_highs": "a sparse row containing confirmed high pivots",
    "pivot_lows": "a sparse row containing confirmed low pivots",
    "min_points": "the fewest valid points required before an output exists",
    "max_points": "the largest number of recent points used in the calculation",
    "min_prominence": "the minimum size or prominence required for a pivot",
    "min_separation_bars": "the minimum candle distance between accepted observations",
    "min_trend_duration": "the minimum candles over which the structural sequence must persist",
    "max_trend_duration": "the maximum candles allowed for the structural sequence",
    "min_total_movement": "the minimum total movement required across the sequence",
    "method": "the predefined calculation or fitting method to use",
    "quantile": "the selected quantile when a quantile-based method is used",
    "output": "which measurement the function returns, such as price, slope, age, or state",
    "max_age": "how many candles an old object may remain available",
    "maximum_age": "how many candles an old object may remain available",
    "min_fit_score": "the lowest accepted numerical quality score for a fitted object",
    "fit_score": "a previously calculated fit-quality row",
    "slope": "a previously calculated slope row",
    "average_error": "the average distance between observations and a fitted object",
    "tolerance": "the allowed distance around a level or object",
    "level": "the numerical price level being measured",
    "upper": "the upper boundary row",
    "lower": "the lower boundary row",
    "width_method": "how a channel or zone width is calculated",
    "width_value": "the multiplier or size used by the selected width method",
    "max_width": "the largest accepted range width",
    "max_slope": "the steepest accepted range slope",
    "selection": "which valid candidate is kept when several exist",
    "event": "a previously created pulse or event row to count or remember",
    "start_event": "the pulse that opens a measurement episode",
    "end_event": "the pulse that closes a measurement episode",
    "event_mode": "how values in the event row are recognized as events",
    "event_value": "the numerical event value to match when the chosen mode needs one",
    "maximum_duration": "an optional candle limit for an unfinished episode",
    "include_start": "whether the opening candle is included in the measurement",
    "include_end": "whether the closing candle is included in the measurement",
    "restart_on_new_start": "whether a new start resets an already open episode",
    "reopen_on_boundary": "whether a repeated boundary closes one episode and starts the next",
    "mode": "the predefined behavior or event type selected for this function",
    "value": "the numerical value watched, stored, or transformed",
    "operation": "the aggregation applied to the selected values",
    "statistic": "the summary measure returned by the function",
    "percentile": "the requested rank or percentile threshold",
    "minimum": "the lower accepted value or bound",
    "maximum": "the upper accepted value or bound",
    "multiplier": "the amount by which the source is multiplied",
    "offset": "a fixed addition, lag, or candle separation depending on the function",
    "signed": "whether the output preserves direction with positive and negative signs",
    "unit": "whether movement is expressed as price, percent, or another supported unit",
    "degree": "the degree of the fitted curve",
    "count": "a required number of observations or events",
    "observations": "the row or number of observations being summarized",
    "minimum_observations": "the fewest valid observations required for an output",
    "touch_count": "a previously measured number of touches",
    "violation_count": "a previously measured number of violations",
    "volatility": "the volatility row used as an input or dynamic scale",
    "change_window": "the candle window over which change is measured",
    "observation_bars": "the candle window in which observations are collected",
    "acceleration_bars": "the candle separation used to measure acceleration",
    "minimum_change": "the smallest change accepted as a direction change",
    "min_distance": "the minimum distance required between selected points",
    "min_segment_bars": "the minimum length of one fitted piece or segment",
    "excursion_reference": "the baseline used when measuring maximum excursion",
    "recovery_reference": "the baseline used when measuring recovery",
    "target_state": "the state code the function is waiting for",
    "structure_state": "a previously calculated numerical market-structure state",
}


def _parameter_guide(signature: str) -> str:
    """Explain every recognized input that appears in one reference signature."""

    notes: list[str] = []
    for name, explanation in _PARAMETER_HELP.items():
        if re.search(rf"\b{re.escape(name)}\b", signature):
            notes.append(f"- `{name}`: {explanation}.")
    if not notes:
        return ""
    return "\n\n**Input guide**\n\n" + "\n".join(notes)


_engine_reference_by_name_kind = {
    (str(entry["name"]), str(entry["kind"])): entry
    for entry in ENGINE_REFERENCE_ENTRIES
}


_FEATURE_CATEGORIES = {
    "Candle measurements": {
        "true_range", "atr", "candle_body", "candle_range", "upper_wick",
        "lower_wick", "body_to_range", "close_location", "candle_overlap",
    },
    "Rolling statistics": {
        "formula", "linear_transform", "observation_statistic", "rolling_min", "rolling_max",
        "rolling_mean", "rolling_std", "rolling_mad", "rolling_volatility",
        "rolling_percentile", "zscore", "compression_score",
    },
    "Movement and distance": {
        "normalized_distance", "change", "slope", "acceleration", "path_length",
        "movement_efficiency", "direction_changes", "break_distance",
        "maximum_excursion", "maximum_break_distance", "recovery_fraction",
    },
    "Pivots and swings": {
        "pivot_price", "last_pivot_price", "pivot_age", "pivot_spacing",
        "pivot_prominence", "swing_size", "swing_duration", "swing_direction",
        "filter_points", "significant_swing_price", "select_points", "trend_points",
        "structure_state", "structure_run_length", "last_structural_high",
        "last_structural_low",
    },
    "Trendlines and channels": {
        "fit_trendline", "fit_curve", "piecewise_trend", "fit_trend_channel",
        "channel_position", "channel_width", "trendline_touch_count",
        "trendline_error", "trendline_strength", "select_active_trendline",
    },
    "Levels and ranges": {
        "cluster_points", "price_cluster_level", "price_cluster_boundary",
        "support_zone", "resistance_zone", "level_touch_count",
        "level_violation_count", "level_rejection_size", "level_age",
        "bars_beyond_level", "range_upper", "range_lower", "range_width",
        "range_position", "range_duration", "select_active_level",
        "select_active_zone",
    },
    "Events and memory": {
        "bars_since_cross", "event_pulse", "event_count", "event_window_extreme",
        "event_projection",
    },
    "Gaps": {
        "gap_size", "three_bar_gap_size", "last_gap_upper", "last_gap_lower",
        "gap_age", "gap_fill_percentage", "active_gap_count",
    },
}


def _feature_category(feature_name: str) -> str:
    for category, names in _FEATURE_CATEGORIES.items():
        if feature_name in names:
            return category
    return "Other features"


_EXAMPLE_VALUE_BY_PARAMETER = {
    "source": "close(btc)",
    "reference": "sma(btc, 50)",
    "open": "open(btc)",
    "high": "high(btc)",
    "low": "low(btc)",
    "close": "close(btc)",
    "lookback": "20",
    "bars": "5",
    "acceleration_bars": "5",
    "normalizer": "atr14",
    "points": "pivot_lows",
    "pivots": "pivot_lows",
    "pivot_highs": "pivot_highs",
    "pivot_lows": "pivot_lows",
    "upper": "channel_upper",
    "lower": "channel_lower",
    "trendline": "active_line",
    "fit_score": "line_fit",
    "touch_count": "line_touches",
    "level": "support",
    "event": "observed_event",
    "start_event": "start_event",
    "end_event": "end_event",
    "value": "active_line",
    "slope": "line_slope",
    "volatility": "vol20",
    "structure_state": "structure",
    "target_state": "1",
    "excursion_reference": "swing_low",
    "recovery_reference": "active_line",
}


_FEATURE_EXAMPLE_OVERRIDES = {
    "formula": "ratio = close(eth) / close(btc)  # arithmetic is materialized automatically",
    "pivot_price": "pivot_lows = pivot_price(source=low(btc), direction=low, left_bars=5, right_bars=3)",
    "trend_points": "higher_lows = trend_points(points=pivot_lows, direction=up, min_points=5, min_trend_duration=30)",
    "fit_trendline": "support_line = fit_trendline(points=pivot_lows, method=robust_regression, min_points=5, max_points=5, output=price)",
    "event_pulse": "break_event = event_pulse(source=close(btc), reference=support_line, mode=cross_below)",
    "event_count": "episode_count = event_count(event=observed_event, start_event=start_event, end_event=end_event, output=completed)",
    "event_window_extreme": "episode_low = event_window_extreme(source=low(btc), start_event=start_event, end_event=end_event, operation=min, maximum_duration=20)",
    "event_projection": "continued_line = event_projection(value=support_line, slope=line_slope, event=break_event, maximum_duration=20)",
    "observation_statistic": "usual_count = observation_statistic(source=episode_count, statistic=mean, observations=20, minimum_observations=5)",
    "fit_trend_channel": "channel_upper = fit_trend_channel(source=close(btc), lookback=100, width_method=std, width_value=2, output=upper)",
    "cluster_points": "support = cluster_points(points=pivot_lows, tolerance=0.5, normalizer=atr14, min_points=3, output=price)",
    "support_zone": "support = support_zone(points=pivot_lows, tolerance=0.5, normalizer=atr14, min_points=3, output=price)",
    "resistance_zone": "resistance = resistance_zone(points=pivot_highs, tolerance=0.5, normalizer=atr14, min_points=3, output=price)",
}


def _feature_example(feature_name: str) -> str:
    """Return a concrete LiteScript call shape for every registered feature."""

    override = _FEATURE_EXAMPLE_OVERRIDES.get(feature_name)
    if override:
        return override
    parameters = _FEATURE_POSITIONAL.get(feature_name, ())
    arguments = [
        f"{parameter}={_EXAMPLE_VALUE_BY_PARAMETER.get(parameter, parameter)}"
        for parameter in parameters
    ]
    joined = ", ".join(arguments)
    return f"result = {feature_name}({joined})"


FEATURE_REFERENCE_ENTRIES = []
for feature_name, registered in sorted(FEATURE_REGISTRY.items()):
    source = _engine_reference_by_name_kind.get((feature_name, "Advanced feature"))
    source_usage = str(source.get("usage", "")) if source is not None else ""
    detailed_usage = (
        source_usage
        if "**Inputs:**" in source_usage or "**Example:**" in source_usage
        else ""
    )
    signature = (
        _named_lite_signature(feature_name, source["signature"])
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
            (detailed_usage + "\n\n" if detailed_usage else "")
            + "**LiteScript use:** Give the result a clear name on the left of `=`. "
            "Supply chart rows, indicators, or earlier named features where the signature asks "
            "for inputs. Values marked optional may be omitted; displayed defaults are used when "
            "you omit them. The result becomes a numerical row that a later feature or comparison "
            "can use. Structural functions may return no value on candles where no valid structure "
            "exists."
            + positional_note
            + _parameter_guide(signature),
            category=_feature_category(feature_name),
            example=_feature_example(feature_name),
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
    source_usage = str(source.get("usage", "")) if source is not None else ""
    detailed_usage = (
        source_usage
        if "**Inputs:**" in source_usage or "**Example:**" in source_usage
        else ""
    )
    signature = (
        _named_lite_signature(state_name, source["signature"])
        if source else f"{state_name}(named_inputs...)"
    )
    STATE_REFERENCE_ENTRIES.append(
        _reference(
            state_name,
            "Portfolio state",
            f"state_name = {signature}",
            str(source.get("description") if source else "Current portfolio-state calculation."),
            (detailed_usage + "\n\n" if detailed_usage else "")
            + "**LiteScript use:** Assign it before any later state calculation or order rule that "
            "references its name. It reads the portfolio simulation state at that candle and "
            "returns one numerical value for later state conditions or state-based sizing."
            + _parameter_guide(signature),
        )
    )


LITESCRIPT_REFERENCE_ENTRIES = (
    LANGUAGE_REFERENCE_ENTRIES
    + FEATURE_REFERENCE_ENTRIES
    + STATE_REFERENCE_ENTRIES
)
LITESCRIPT_REFERENCE_ENTRIES = tuple(
    entry for entry in LITESCRIPT_REFERENCE_ENTRIES
    if entry["name"] != "legacy"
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
