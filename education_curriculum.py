"""Structured PocketQuant curriculum.

The curriculum has three explicit lesson roles:
- ai: using the natural-language compiler well
- code: writing and reviewing deterministic DSL
- human: research judgement, risk, and market mechanics
"""

from __future__ import annotations

from price_action_features import FEATURE_REGISTRY
from feature_system_prompt import FEATURE_LANGUAGE_GUIDE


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
        "description": registered.description,
        "usage": (
            "Create a uniquely named column in `features`. Replace column inputs "
            "with `(interval_asset_column)`, supply numerical parameters directly, "
            "and use one of the displayed `|` choices for text parameters. Parameters "
            "marked optional may be omitted. The result is a numerical column that "
            "can be referenced in `comparisons` or by a later feature."
        ),
    }
    for name, registered in sorted(FEATURE_REGISTRY.items())
]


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
Hello, Trader.

You are not here to study syntax before testing your first idea. Open
**Natural Language**, leave **Standard features** selected, and explain the idea
as you would to another person.

For your first run, copy this:

> On BTC-USD using 1-hour candles, test a long strategy. Enter when RSI 14
> crosses below 30. Exit when RSI crosses above 50. Use a 3% stop loss.

Press **Send**. PocketQuant translates the sentence, validates the rules, loads
the data, and runs the backtest. That is enough for a first experiment.

You may be surprised by a few things. Results can vary because the prompt leaves
some decisions open—for example, it does not specify a take-profit target. The AI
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
            "BTC-USD 1h long; EMA trend, RSI trigger, explicit exit, 3% stop.",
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
Ask the model to translate an observation. Do not ask it to manufacture profit.

Good prompt components:

- Observable inputs: price, volume, indicator, feature or another market.
- Numerical parameters: lookbacks, thresholds and time windows.
- Event ordering: what must happen first and how quickly the next event follows.
- Action: entry, pause or exit.
- Risk: only the controls you deliberately want tested.

Replace `buy strong momentum` with `enter when 20-bar slope is above 0.08 ATR per
bar and movement efficiency is at least 0.35`. Replace `near support` with a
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
        "Choose Standard or Advanced features",
        4,
        """
Use **Standard features** for OHLCV, SMA, EMA, RSI, Bollinger values, MACD,
historical reducers and ordinary comparisons. It uses the smaller prompt and is
usually cheaper and faster.

Use **Advanced price-action features** when the request needs named calculated
columns such as causal pivots, fitted lines, channels, structural levels, gap
state, normalized movement or curve measurements.

Advanced mode does not replace comparisons. It creates numbers; comparisons
still decide what is true.
""",
        "Choose the smallest language capable of expressing the observation.",
        "Which request requires Advanced mode?",
        [
            "RSI 14 crosses above 30.",
            "Fit a robust line through confirmed higher lows.",
            "Close is above EMA 50.",
        ],
        1,
        "Confirmed points and fitted geometry require the feature compiler.",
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
Let us build one small idea: **enter when RSI is oversold and leave when it
recovers**. You do not need to understand the whole DSL before starting.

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
        "Entry, pause, exit and Boolean time",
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
            "Buy when momentum feels convincing.",
            "Enter next bar after RSI crosses above 30.",
            "Buy when the market looks safe.",
        ],
        1,
        "The event and timing are defined before the outcome.",
    ),
    _chapter(
        "human_lookahead",
        "human",
        "Research discipline",
        "Information first, decision second, fill third",
        7,
        """
A completed candle is known only when it closes. A decision using that close
cannot guarantee a fill at the same close. Confirmed pivots are known only after
their configured `right_bars` have completed.

Other leakage sources include centered windows, backward filling, revised data,
survivorship-biased universes and choosing parameters on the final evaluation
sample.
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

Position size should follow a predetermined risk budget and plausible stop
distance. A strategy that cannot survive its expected variation cannot compound.
Risk controls do not create an edge; they limit the damage when assumptions fail.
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
        "Testing honestly",
        "Try to disprove the strategy",
        8,
        """
Separate development data from untouched evaluation data. Check neighboring
parameters, different periods, regimes, markets and higher costs. Report failed
tests rather than only the best run.

A broad stable region is more credible than one isolated optimum. Compare against
simple benchmarks. Use walk-forward procedures when parameters are periodically
re-estimated.
""",
        "A serious backtest is designed to expose failure, not decorate an idea.",
        "Which result is more credible?",
        [
            "One parameter wins while every neighbor loses.",
            "A broad parameter region remains useful out of sample after costs.",
            "The best of ten thousand unreported trials.",
        ],
        1,
        "Stability and untouched evidence reduce fitting risk.",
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

We know you are probably not here to read tutorials. If you want to begin
immediately, go to **Natural Language**, describe a strategy, and receive a
backtest within seconds. You do not need to learn the DSL first.

Still, a short introduction will help you turn ideas into market simulations
more clearly. PocketQuant can translate ordinary language into deterministic
rules, but the quality of an experiment still depends on what you ask it to
test. The next few short chapters explain what a strategy really is, when a
backtest makes a decision, and how to describe an observation without becoming
lost in technical language.

You can take either route:

- **Start immediately:** create a simple strategy in Natural Language.
- **Understand the machinery:** continue to *Discipline is key*, then read
  *How the backtest works*. We strongly recommend this route to both new traders
  and experienced coders.

Nothing here asks you to become a programmer before testing your first idea.
The course simply gives you better control over what the computer actually does.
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
        "Discipline is key",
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
same decision. You can now create a simple strategy, or continue to *How the
backtest works*. We recommend understanding the latter before judging results.
""",
        "Trading discipline means converting an intuition into explicit, repeatable, auditable rules.",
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
2. **What do the rules say now?** Indicators and features create numerical
   measurements. Comparisons turn those numbers into true or false facts.
   Entry, pause, and exit logic decides what action those facts permit.
3. **When can that action be executed?** A decision made from a completed candle
   cannot assume a guaranteed fill at an earlier price. The engine applies its
   execution, position, cost, and risk rules before recording a trade.

The result page is therefore an audit trail. Signal counts tell you whether the
idea activated. Paused signals reveal blocked entries. Trades show what was
actually executed. Equity and drawdown describe the simulated path under the
chosen assumptions.

A profitable result does not prove that a strategy will work, and a backtest can
still be wrong because of data, assumptions, costs, implementation mistakes, or
overfitting. Its purpose is narrower and more useful: it tells you what these
exact rules would have done under this exact historical simulation.
""",
        "A causal backtest separates available information, rule evaluation, and later execution.",
        "What does a backtest establish?",
        ["What exact rules did in a simulation", "Guaranteed future performance", "Investment advice"],
        0,
        "Historical simulation tests a defined rule set under defined assumptions.",
    ),
]

HUMAN_FRIENDLY_INTRO_CHAPTERS[0]["chapter_links"] = [
    ("Create a simple strategy", "ai_one_minute"),
    ("Continue: Discipline is key", "discipline_is_key"),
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
            "true_range", "atr", "rolling_min", "rolling_max", "rolling_mean",
            "rolling_std", "rolling_mad", "rolling_volatility",
            "rolling_percentile", "zscore", "normalized_distance", "change",
        ],
        """
These functions establish scale, history and relative position. ATR and true range
measure movement in price units. Rolling statistics describe the recent sample.
`normalized_distance` turns `source - reference` into comparable ATR or volatility
units. `rolling_percentile` and `zscore` describe location relative to history.

Typical chain: calculate ATR, calculate a level, then calculate the signed distance
between price and that level divided by ATR.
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
        ["bars_beyond_level", "bars_since_cross", "level_age"],
        """
These functions turn temporal relationships into numbers. `bars_beyond_level`
counts a current consecutive run. `bars_since_cross` counts elapsed bars after a
directional crossing. Comparisons can then require five bars beyond a line or a
return within two bars without adding a new action language.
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
                f"**What it calculates:** {registered.description}\n\n"
                f"**Function call:** `{_feature_signature(function_name)}`\n\n"
                "**Inputs:** column inputs use `(interval_asset_column)`; numbers "
                "set lookbacks, thresholds, distances, or ages; text choices split "
                "by `|` select a mode. Inputs marked optional may be omitted. The "
                "result is one numerical column under the feature name you choose.\n"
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
    chapters.append(
        _chapter(
            "feature_complete_syntax",
            "code",
            "Feature reference",
            "Complete feature syntax sheet",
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


EDUCATION_CHAPTERS = (
    HUMAN_FRIENDLY_INTRO_CHAPTERS
    + CORE_CHAPTERS[:5]
    + [DSL_FROM_ZERO_CHAPTER]
    + CORE_CHAPTERS[5:]
    + _feature_reference_chapters()
)
