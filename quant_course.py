"""Beginner-to-researcher curriculum for the PocketQuant learning workspace."""

from __future__ import annotations


def _chapter(
    chapter_id: str,
    section: str,
    title: str,
    lesson: str,
    takeaway: str,
    minutes: int = 8,
    *,
    role: str = "human",
    example: str = "",
    core_lesson: str = "",
    objectives: tuple[str, ...] = (),
    exercises: tuple[dict, ...] = (),
) -> dict:
    return {
        "id": chapter_id,
        "track": "Quant Foundations",
        "section": section,
        "title": title,
        "minutes": minutes,
        "role": role,
        "lesson": lesson.strip(),
        "core_lesson": core_lesson.strip(),
        "takeaway": takeaway,
        "dsl_example": example.strip(),
        "objectives": list(objectives),
        "exercises": list(exercises),
    }


def _exercise(level: str, prompt: str, solution: str) -> dict:
    def clean_math(value: str) -> str:
        # Non-raw exercise literals may contain TeX commands beginning with a
        # Python control escape (for example \bar or \tau). Restore those
        # characters before Markdown receives the formula.
        return (
            value.replace("\x07", "\\a")
            .replace("\x08", "\\b")
            .replace("\x0c", "\\f")
            .replace("\n", "\\n")
            .replace("\r", "\\r")
            .replace("\x0b", "\\v")
            .replace("\t", "\\t")
        )

    return {
        "level": level,
        "prompt": clean_math(prompt.strip()),
        "solution": clean_math(solution.strip()),
    }


EDUCATION_CHAPTERS = [
    _chapter(
        "hello_trader", "Start here", "Hello, Trader",
        """
You do not need market experience or code to begin. A trading strategy is a set
of rules that decides **what to observe, when to enter, when to exit, and how much
to risk**. PocketQuant lets you test such rules against historical data.

Open **Describe** and write one falsifiable idea. Name the market, candle interval,
entry, exit, and risk limit. For example:

> On BTC-USD one-hour candles, enter long when the 20-period moving average
> crosses above the 50-period average. Exit on the reverse cross. Use a 4% stop.

Run it, then inspect the trades rather than asking whether the headline return is
good. Which dates produced gains? Where did it fail? How long was capital exposed?
That is the first research loop: **state, simulate, inspect, revise**.
""",
        "A backtest is an experiment on explicit rules, not proof that a strategy will work.",
        6, role="ai",
    ),
    _chapter(
        "market_basics", "Market foundations", "What Is a Market?",
        """
A market matches buyers with sellers. The **bid** is the best displayed buying
price and the **ask** is the best displayed selling price. Their difference is the
spread. A market order prioritizes execution; a limit order prioritizes price but
may never fill. Every simulated trade must make an assumption about these facts.

A candle compresses transactions into open, high, low, close, and volume. A
one-hour close is not every path price took during that hour. Consequently, a
candle backtest cannot know the exact intrabar order of two levels unless the
engine has finer data and an explicit fill model.
""",
        "Prices, candles, and fills are measurements with limitations, not a perfect recording of reality.",
    ),
    _chapter(
        "returns", "Market foundations", "Price, Returns, and Compounding",
        """
An absolute price change is `P_t - P_(t-1)`. A simple return is
`r_t = P_t / P_(t-1) - 1`. A log return is `g_t = ln(P_t / P_(t-1))`.
Simple returns describe account changes; log returns add cleanly through time.

Compounding is multiplicative: wealth after returns `r_1 ... r_n` is
`W_n = W_0 * product(1 + r_t)`. A 50% loss requires a 100% gain to recover.
Arithmetic average return therefore does not determine terminal wealth.

Exercise: calculate the final value of 100 after +10%, -10%, and +5%. Then compare
it with `100 * (1 + average return)^3` and explain the difference.
""",
        "Trading performance compounds; averages alone can hide the path taken by wealth.",
        10,
    ),
    _chapter(
        "long_short", "Market foundations", "Long, Short, Leverage, and Margin",
        """
A long position gains when price rises. A short position borrows or synthetically
sells exposure and gains when price falls. Shorting introduces borrow availability,
fees, recalls, and theoretically unlimited loss. Leverage scales both gains and
losses and can force liquidation before a thesis has time to resolve.

Notional exposure is `quantity * price`. Gross exposure adds absolute notionals;
net exposure subtracts shorts from longs. A hedged-looking book can have low net
exposure but large gross exposure and substantial basis or correlation risk.
""",
        "Direction, notional, gross exposure, and net exposure answer different risk questions.",
    ),
    _chapter(
        "costs", "Market foundations", "The Friction Ledger",
        """
Realistic research subtracts commissions, spread, slippage, financing, borrow
costs, and market impact. Turnover is the amount traded relative to capital.
Small gross edges with high turnover are especially fragile.

Write a cost ledger before testing: assumed spread, fee per trade, slippage rule,
funding or borrow rate, and whether these assumptions worsen in volatile periods.
Then rerun at two and three times the baseline cost. If the conclusion disappears,
the strategy depends on an execution advantage you have not established.
""",
        "Net expectancy after stressed costs matters; gross backtest profit does not.",
    ),
    _chapter(
        "random_variables", "Mathematics", "Random Variables and Distributions",
        """
A random variable assigns a number to an uncertain outcome. A return series is a
sample from a process whose distribution is unknown and may change. The mean
estimates location; the median is the middle observation; quantiles describe the
tails. Variance is the average squared distance from the mean, and standard
deviation is its square root.

Financial returns are often skewed, heavy-tailed, autocorrelated, and regime
dependent. A normal distribution is a model, not a law. Always inspect a histogram,
quantiles, extreme observations, and time ordering before trusting a summary.
""",
        "A few sample statistics cannot fully describe a changing, heavy-tailed return process.",
        10,
    ),
    _chapter(
        "expectation_variance", "Mathematics", "Expectation, Variance, and Estimation Error",
        """
Expected value is the probability-weighted average outcome:
`E[X] = sum p_i x_i`. Variance is `E[(X - E[X])^2]`. In data, both are estimates.
The standard error of an independent sample mean is approximately
`s / sqrt(n)`, but serial dependence reduces the effective sample size.

A profitable sample mean can therefore be noise. Report the estimate, uncertainty,
number of independent opportunities, and stability across subperiods. More candles
do not necessarily mean more independent bets when positions overlap.
""",
        "An edge estimate without uncertainty and effective sample size is incomplete.",
        11,
    ),
    _chapter(
        "shape", "Mathematics", "Distribution Shape: Skew, Tails, and Drawdowns",
        """
**Skewness** measures asymmetry. Negative skew often means frequent small gains
and rare large losses. **Kurtosis** reflects tail weight and concentration, not
simply whether a chart looks peaked. Tail quantiles show losses exceeded only a
small fraction of the time.

Maximum drawdown is the largest peak-to-trough wealth decline:
`DD_t = W_t / max(W_0...W_t) - 1`. It depends on ordering, unlike variance.
Also inspect drawdown duration, recovery time, worst trade, losing streaks, and
the contribution of the best few trades.
""",
        "Return shape and path risk can make two strategies with the same average radically different.",
        12,
    ),
    _chapter(
        "volatility", "Mathematics", "Volatility and Its Many Meanings",
        """
Historical volatility is usually the standard deviation of returns. Annualized
volatility is often `sigma_period * sqrt(periods_per_year)`, an approximation that
assumes stable variance and weak dependence. Realized volatility changes over time
and clusters: large moves tend to follow large moves.

ATR measures price range in price units; return volatility measures dispersion in
percentage terms. Rolling windows react with delay and their length is a modeling
choice. Compare close-to-close volatility, range-based measures, and rolling
quantiles rather than treating one number as true volatility.
""",
        "Volatility is time-varying, estimator-dependent, and central to both signals and position sizing.",
        12,
    ),
    _chapter(
        "covariance_correlation", "Mathematics", "Covariance and Correlation",
        """
Covariance measures whether two returns vary together. Correlation standardizes it:
`rho_xy = cov(X,Y) / (sigma_X sigma_Y)`, bounded between -1 and 1. Correlation is
not causation, is unstable through time, and mainly captures linear dependence.

Portfolio variance is `w' Sigma w`, so cross-asset covariance matters as much as
individual volatility. Estimate correlations with aligned timestamps and matching
return intervals. Inspect rolling values and crisis periods: diversification often
weakens exactly when common risk factors dominate.
""",
        "Diversification depends on changing covariance, not the number of ticker symbols.",
        13,
    ),
    _chapter(
        "zscore", "Mathematics", "Z-Scores and Standardization",
        """
A z-score is `z_t = (x_t - mean_t) / std_t`. It expresses distance from a chosen
reference mean in chosen standard-deviation units. Every word matters: the series,
window, estimator, and timing determine the value.

Use only information available at time `t`; fit rolling or training-sample moments
without future observations. A z-score of 2 does not guarantee a reversal and is
not automatically a 2.5% tail event when data are non-normal. It is a normalized
measurement that can support a hypothesis.
""",
        "A z-score is relative to an explicitly estimated baseline, not a universal probability statement.",
        10,
    ),
    _chapter(
        "stochastics", "Mathematics", "Stochastic Processes and Dependence",
        """
A stochastic process is a sequence of random variables indexed by time. Trading
data may show autocorrelation in returns, stronger autocorrelation in absolute
returns, seasonality, structural breaks, and changing variance. **Stationarity**
roughly means relevant distributional properties remain stable; markets rarely
satisfy it perfectly.

A random walk has independent increments and no predictable direction from its
level alone. Mean-reverting and trending processes behave differently. Diagnose
rather than assume: plot returns, rolling moments, autocorrelation, transition
behavior, and performance conditioned on regimes.
""",
        "Time order and dependence are part of the data-generating process and must survive every validation design.",
        14,
    ),
    _chapter(
        "probability_bayes", "Mathematics", "Conditional Probability and Bayesian Updating",
        """
Conditional probability asks about `P(A | B)`, the chance of A given B. Bayes'
rule updates a prior belief with evidence. A signal can have high accuracy yet be
useless when gains are small, losses are large, or the event is rare.

Express a strategy as conditional distributions: how do future returns differ
when the setup is present? Compare the full distribution, not only win rate. Begin
with a skeptical prior because thousands of plausible rules compete for attention;
require stronger evidence as flexibility increases.
""",
        "Signals change conditional outcome distributions; win rate alone does not define value.",
        11,
    ),
    _chapter(
        "signals", "From ideas to rules", "Signals, States, and Events",
        """
A **state** remains true, such as price above a moving average. An **event** occurs
at a transition, such as crossing above it. Confusing the two can create repeated
entries. A complete strategy separates observations, entry events, exit events,
execution price, direction, sizing, and risk controls.

First write the rule in plain language. Then express each condition as a yes/no
question that could be answered using only the current and prior candles. Finally,
write the same rule in LiteScript and compile after each block.
""",
        "Precise strategies distinguish persistent states from one-time transitions.",
        9, role="code",
        example="""btc = asset(BTCUSD, 1h)
fast = sma(btc, 20)
slow = sma(btc, 50)

entry = cross_above(fast, slow)
exit = cross_below(fast, slow)
direction = long
execution = close(btc)
stop_loss = 4%""",
    ),
    _chapter(
        "trend_mean_reversion", "From ideas to rules", "Trend, Mean Reversion, and Breakouts",
        """
Trend strategies bet that movement persists; mean-reversion strategies bet that a
deviation contracts; breakout strategies bet that leaving a range reveals new
information or order flow. These are hypotheses about conditional returns, not
indicator families.

For each idea, state the proposed mechanism, measurement, entry timing, invalidation,
and environment where it should fail. Compare simple baselines before adding
filters. A filter that improves one sample may merely reduce the number of losing
observations by chance.
""",
        "Start with a market mechanism and falsifiable prediction, then choose measurements.",
    ),
    _chapter(
        "momentum_oscillators", "From ideas to rules", "Momentum and Oscillators",
        """
Momentum measures change over a horizon. RSI compares smoothed positive and
negative moves; stochastic oscillators locate the close within a recent high-low
range. Their labels such as “overbought” do not imply price must reverse.

Indicator windows overlap, so adjacent values are dependent. Test whether a level,
cross, slope, or persistence condition matches the mechanism. Document warm-up
periods and whether thresholds were selected before or after seeing results.
""",
        "An oscillator is a transformation of price, not independent confirmation or a forecast by itself.",
        10,
    ),
    _chapter(
        "regression", "Models", "Regression Without Self-Deception",
        """
Linear regression models `y = alpha + beta*x + error`. Coefficients summarize a
conditional linear relationship under assumptions about specification and errors.
R-squared is in-sample fit, not tradability or causal evidence.

Residuals should be inspected for autocorrelation, changing variance, outliers,
and regime shifts. Standardize features using training data only. Evaluate forecasts
chronologically and compare with a simple no-change or historical-mean baseline.
Regularization can reduce variance but does not repair leakage or a bad target.
""",
        "A model earns attention through out-of-sample decisions after costs, not in-sample fit.",
        13,
    ),
    _chapter(
        "classification", "Models", "Classification, Thresholds, and Calibration",
        """
A classifier estimates a class or probability, such as whether next-period return
is positive. Accuracy is misleading with imbalanced outcomes. Precision, recall,
confusion matrices, calibration, and the economic payoff at each decision threshold
provide different information.

Choose thresholds using training data and costs. A calibrated 55% probability can
be useful; an uncalibrated 90% score may not be. Convert predictions into positions
with an explicit rule, then evaluate the resulting return stream.
""",
        "Prediction metrics and trading utility connect only through an explicit, cost-aware decision rule.",
        12,
    ),
    _chapter(
        "position_sizing", "Risk", "Position Sizing and Risk Budgets",
        """
Position sizing controls how strongly an uncertain estimate affects capital.
Fixed notional, fixed fraction, volatility targeting, and risk-parity style rules
make different assumptions. A simple volatility target scales weight roughly as
`target volatility / estimated volatility`, subject to caps.

Kelly sizing maximizes expected log growth under known probabilities; those inputs
are never known precisely, so full Kelly can be dangerously aggressive. Use
conservative caps, stress estimation error, and aggregate correlated exposures.
""",
        "Sizing is part of the strategy and must reflect uncertainty, liquidity, and portfolio concentration.",
        12,
    ),
    _chapter(
        "risk_metrics", "Risk", "Drawdown, VaR, Expected Shortfall, and Survival",
        """
Value at Risk estimates a loss quantile over a horizon. Expected Shortfall averages
losses beyond that quantile. Both depend on the model and history used. Neither
captures every path, liquidity event, gap, or structural break.

Combine distribution metrics with drawdown, time under water, exposure, leverage,
concentration, scenario shocks, and operational limits. Risk controls should define
what happens before a threshold is breached, including sizing reductions and halt
conditions.
""",
        "Risk is multidimensional; survival requires limits that do not depend on one estimated statistic.",
        11,
    ),
    _chapter(
        "backtest_clock", "Backtesting", "The Backtest Clock and Causality",
        """
At every simulated decision, ask: **what was known, when was it known, and at what
price could action occur?** A signal using a candle's close generally cannot fill
at an earlier price on that same candle. Features, universe membership, and data
adjustments must be available at the simulated time.

Write a timeline for signal observation, order submission, fill, fees, stop checks,
and position update. If two intrabar events compete, use finer data or a conservative
documented assumption.
""",
        "Causal timing is the foundation of a credible backtest.",
        12,
    ),
    _chapter(
        "biases", "Backtesting", "Leakage and the Major Biases",
        """
Look-ahead bias uses future information. Survivorship bias excludes failed assets.
Selection bias chooses data after seeing outcomes. Data-snooping bias reports the
winner among many trials. Revised economic data, adjusted prices, and today's
index membership can all leak knowledge unavailable historically.

Create a bias checklist for every dataset and feature: timestamp, release delay,
revision policy, universe history, missing values, corporate actions, and delistings.
No performance metric can rescue contaminated chronology.
""",
        "Before optimizing a strategy, prove that its data and decisions are historically available.",
        13,
    ),
    _chapter(
        "splits", "Backtesting", "Train, Validation, Test, and Walk-Forward",
        """
Training data develops and fits the idea. Validation data chooses among alternatives.
The test set estimates performance once after choices are frozen. Time-series splits
must preserve chronology; random shuffling usually leaks regimes and neighboring
observations.

Walk-forward analysis repeatedly trains on the past and evaluates the next unseen
window. Purging and embargoes help when labels or positions overlap split boundaries.
Record every test-set inspection: repeated peeking converts the test set into another
validation set.
""",
        "Untouched chronological data is a scarce research resource.",
        13,
    ),
    _chapter(
        "overfitting", "Backtesting", "How Overfitting Happens",
        """
Overfitting occurs when choices capture sample noise rather than a stable mechanism.
It grows with parameters, indicators, assets, thresholds, retries, and researcher
judgment. The effective number of trials includes abandoned ideas, not only the
final grid search.

Prefer fewer degrees of freedom, predeclare hypotheses and metrics, keep a research
log, and compare against simple baselines. Demand broad parameter plateaus rather
than one sharp optimum. Penalize complexity and treat unexpectedly smooth results
as a reason to audit, not celebrate.
""",
        "Research flexibility is a hidden parameter and must be controlled like model complexity.",
        14,
    ),
    _chapter(
        "multiple_testing", "Backtesting", "Multiple Testing and False Discoveries",
        """
At a 5% significance threshold, testing many useless rules will still produce some
apparently significant winners. Correlated trials complicate the count but do not
remove the problem. Report the full search, not only the winner.

Use economic priors, holdouts, false-discovery controls, deflated performance
statistics, and independent replication. A tiny p-value does not measure effect
size, implementation feasibility, or probability that the mechanism persists.
""",
        "The more ideas you try, the stronger the evidence required from the survivor.",
        12,
    ),
    _chapter(
        "robustness", "Backtesting", "Robustness and Stress Testing",
        """
A credible result should not depend on one asset, date range, parameter, or cost
assumption without a strong reason. Test neighboring parameters, delayed entries,
higher costs, missing trades, alternative samples, and distinct regimes. Inspect
trade-level contribution and remove the best few outcomes.

Robustness does not mean every variant must profit. It means behavior changes in a
way consistent with the hypothesis rather than collapsing unpredictably. Define
failure criteria before running the stress suite.
""",
        "Stress tests seek the boundaries of an idea, not cosmetic confirmation.",
        12,
    ),
    _chapter(
        "metrics", "Backtesting", "Reading Performance Metrics",
        """
Total return needs a horizon and capital path. CAGR annualizes compounded growth.
Sharpe compares average excess return with volatility; Sortino focuses on downside
variation. Profit factor is gross gains divided by gross losses. Each can be gamed
by assumptions, sparse trades, smoothing, or selection.

Always pair performance with sample size, turnover, exposure, costs, drawdown,
tail outcomes, stability, and a benchmark. Confidence intervals and subperiod
tables convey more than extra decimal places.
""",
        "No single metric establishes an edge; interpret a coherent evidence set.",
        11,
    ),
    _chapter(
        "portfolio", "Portfolio research", "Portfolio Construction",
        """
Portfolio construction allocates risk across imperfect forecasts. Equal capital is
not equal risk when volatilities differ. Mean-variance optimization is sensitive
to estimated expected returns and covariance; small input changes can produce large
weight changes.

Use constraints, shrinkage, caps, turnover penalties, and scenario analysis. Group
positions by shared economic drivers. Rebalance rules, costs, liquidity, and cash
are part of the historical simulation, not post-processing details.
""",
        "A portfolio is a system of interacting exposures, not a collection of isolated backtests.",
        13,
    ),
    _chapter(
        "regimes_decay", "Portfolio research", "Regimes, Decay, and Monitoring",
        """
Market relationships change as participants, regulation, liquidity, and technology
change. Regime labels are useful only when defined causally and available in real
time. A hindsight label that explains every failure is not a trading rule.

Before deployment, define expected trade frequency, cost, exposure, feature ranges,
and performance bands. Monitor deviations and data quality. Predefine review and
shutdown conditions while remembering that short losing periods can be ordinary
variance and smooth profits can hide a broken feed.
""",
        "A strategy requires a monitored lifecycle and explicit evidence for continued use.",
        11,
    ),
    _chapter(
        "research_protocol", "Research practice", "The Quant Research Protocol",
        """
Use this sequence for every project:

1. State a mechanism and falsifiable prediction.
2. Define data, timestamps, universe, costs, and benchmark.
3. Implement the simplest deterministic rule.
4. Audit causality, fills, accounting, and missing data.
5. Freeze evaluation metrics and chronological splits.
6. Challenge parameters, regimes, costs, and influential trades.
7. Use untouched test data once and report every trial.
8. Paper trade, reconcile expected versus observed behavior, and monitor.

Maintain a research notebook with decisions made before results were known. The
objective is not certainty; it is calibrated evidence and a process another person
could reproduce.
""",
        "A disciplined, reproducible process is more valuable than a spectacular isolated backtest.",
        15,
    ),
    _chapter(
        "capstone", "Research practice", "Capstone: Defend a Strategy",
        """
Build one strategy from a blank page. Submit a research memo containing: hypothesis,
mechanism, data dictionary, causal timeline, LiteScript rules, cost model, benchmark,
split design, trial count, primary metric, uncertainty, stress tests, failure cases,
and monitoring plan.

Then argue the opposite side. Identify the strongest leakage route, most fragile
assumption, plausible alternative explanation, and regime where it should fail.
The capstone passes when a skeptical reader can reproduce the test and understand
why the evidence may still be wrong.
""",
        "Quant competence means being able to build, audit, challenge, and clearly defend a reproducible experiment.",
        20, role="code",
    ),
]


STOCHASTICS_CHAPTERS = [
    _chapter(
        "probability_language", "Stochastics I", "Experiments, Outcomes, and Events",
        r"""
Trading forces us to reason about events whose outcomes are not known in advance.
Before asking whether a strategy is profitable, we need a language that separates
the event we observe from the number we later attach to it.

A **random experiment** is a repeatable procedure with an uncertain result. Its
**sample space** $\Omega$ is the set of all possible elementary outcomes. For one
coin toss, $\Omega=\{H,T\}$. An **event** is a subset of $\Omega$. The event “heads”
is $A=\{H\}$; the certain event is $\Omega$; the impossible event is $\varnothing$.
For a one-period market model we might use $\Omega=\{up, flat, down\}$. The event
“the stop is hit” can contain many price paths, so an event need not be one outcome.

A probability measure $P$ assigns numbers to events and obeys three axioms:

1. $P(A)\geq0$ for every event $A$.
2. $P(\Omega)=1$.
3. For pairwise disjoint events $A_1,A_2,\ldots$,
   $P(\bigcup_i A_i)=\sum_iP(A_i)$.

These sparse axioms imply useful rules. Since $A$ and its complement $A^c$ are
disjoint and cover $\Omega$, $P(A^c)=1-P(A)$. Also
$P(A\cup B)=P(A)+P(B)-P(A\cap B)$: adding both probabilities counts their overlap
twice, so one copy is removed.

In research, $P$ is a model of uncertainty, not a machine that knows tomorrow.
Historical frequencies can inform the model, but market structure and participant
behavior change. No probability model can enumerate every real trading hazard or
predict the true risk of live trading.
""",
        "Probability starts with a sample space, events, and an explicit model; it does not start with a forecast.",
        22,
        objectives=(
            "Distinguish an outcome, an event, and a numerical payoff in your own words.",
            "State the probability axioms and derive the complement and union rules.",
            "Explain why a historical probability model is not the true law of a live market.",
        ),
        exercises=(
            _exercise("Foundation", "For two coin tosses, write the sample space and the event of exactly one head. Compute its probability under a fair independent model.", "The sample space is $\{HH,HT,TH,TT\}$. Exactly one head is $\{HT,TH\}$, so its probability is $2/4=1/2$."),
            _exercise("Trading model", "A candle is classified as up, flat, or down with model probabilities 0.46, 0.04, and 0.50. Find the probability of not being down and identify the assumption hidden in the calculation.", "$P(\{up,flat\})=0.46+0.04=0.50$. We assumed the categories are mutually exclusive, exhaustive, and their probabilities are valid for the period being modeled."),
            _exercise("Proof", "Using only the axioms, prove that $P(\varnothing)=0$ and that $A\subseteq B$ implies $P(A)\leq P(B)$.", "Because $\Omega=\Omega\cup\varnothing$ disjointly, additivity gives $1=1+P(\varnothing)$. Thus $P(\varnothing)=0$. If $A\subseteq B$, then $B=A\cup(B\setminus A)$ disjointly, so $P(B)=P(A)+P(B\setminus A)\geq P(A)$."),
        ),
    ),
    _chapter(
        "counting", "Stochastics I", "Counting Before Calculating",
        r"""
Probability calculations often fail because the outcomes were counted incorrectly.
The **product rule** says that if a procedure has $n_1$ choices, followed by $n_2$
choices for each first choice, it has $n_1n_2$ possible ordered outcomes.

The factorial $n!=n(n-1)\cdots1$ counts arrangements of $n$ distinct objects.
Choosing $k$ objects from $n$ without caring about order gives the binomial
coefficient

$$\binom nk=\frac{n!}{k!(n-k)!}.$$

That coefficient appears in repeated independent yes/no experiments. If a trade
wins with fixed probability $p$, the model probability of exactly $k$ wins in
$n$ independent trades is

$$P(K=k)=\binom nk p^k(1-p)^{n-k}.$$

The combinatorial term counts which $k$ positions contain wins; the remaining
terms give the probability of any one such sequence. This is a binomial model.
It is useful for learning, but real trades rarely have a constant win probability
or independence. Overlapping signals, regimes, and shared exposures violate those
assumptions.
""",
        "Count the outcome structure first, then attach probabilities, and audit every symmetry or independence assumption.",
        20,
        objectives=("Use permutations and combinations correctly.", "Derive the binomial probability mass function.", "Recognize when a binomial trade model is inappropriate."),
        exercises=(
            _exercise("Foundation", "How many unordered five-asset portfolios can be selected from 12 assets?", "$\binom{12}{5}=12!/(5!7!)=792$."),
            _exercise("Calculation", "Under an independent model with win probability 0.4, compute the probability of exactly three wins in five trades.", "$\binom53(0.4)^3(0.6)^2=10(0.064)(0.36)=0.2304$."),
            _exercise("Quant brainteaser", "A researcher tests every nonempty subset of 10 signals. How many specifications is that, before thresholds or assets are varied? Why does this matter?", "Each signal is included or excluded, giving $2^{10}$ subsets; removing the empty set leaves 1023. Selecting the best result among them creates severe multiple-testing bias even if each backtest is coded correctly."),
        ),
    ),
    _chapter(
        "random_variables", "Stochastics I", "Random Variables: Turning Events Into Numbers",
        r"""
In trading, outcomes are never certain. Dealing with that uncertainty is a major
part of research and data analysis, so we need definitions precise enough to check.

A **random variable** is a function $X:\Omega\rightarrow\mathbb{R}$. It assigns a
number to every possible outcome. If we stake one dollar on a fair coin, define
$X(H)=1$ and $X(T)=-1$. The coin outcome is an element of $\Omega$; the profit $X$
is the random variable. A trade return, holding period, or maximum adverse move can
each be modeled as a different random variable on the same set of market paths.

For a discrete random variable with possible values $x_1,\ldots,x_m$, its expected
value is

$$\mathbb E[X]=\sum_{i=1}^{m}x_iP(X=x_i).$$

For the fair wager, $\mathbb E[X]=(1)(1/2)+(-1)(1/2)=0$. Expectation is a weighted
average across possible outcomes. It is not a promised outcome: this wager can
never produce zero on one play.

Variance measures squared distance from the expectation:

$$\operatorname{Var}(X)=\mathbb E[(X-\mu)^2]
=\sum_{i=1}^{m}(x_i-\mu)^2P(X=x_i),\qquad \mu=\mathbb E[X].$$

Read the sigma in words: for every possible value, take its difference from the
average outcome, square that difference so signs do not cancel, weight it by the
value's probability, and add the results. For the fair wager, $\mu=0$ and
$\operatorname{Var}(X)=1$. You either double the stake's value or lose the stake;
zero expectation does not mean zero risk. Standard deviation
$\sigma_X=\sqrt{\operatorname{Var}(X)}$ returns to the units of $X$.

Playing repeatedly motivates a **distribution**: the complete rule assigning
probability to possible values, not merely its mean and variance. Later we will
show why averages of repeated wagers become approximately normal under specific
conditions, and exactly where that claim can fail for trading data.
""",
        "A random variable maps uncertain outcomes to numbers; expectation describes its center, while variance describes dispersion around that center.",
        28,
        objectives=("Define a random variable as a function, not as an unknown number.", "Calculate expectation and variance from sigma notation.", "Explain why zero expected profit can coexist with substantial risk."),
        exercises=(
            _exercise("Foundation", "A trade returns -2%, 1%, or 4% with probabilities 0.25, 0.50, and 0.25. Calculate its expected return.", "$\mathbb E[X]=(-0.02)(0.25)+(0.01)(0.50)+(0.04)(0.25)=0.01$, or 1%."),
            _exercise("Calculation", "For returns -1%, 1%, 3% with equal probability, calculate the mean, variance, and standard deviation.", "The mean is 1%. Deviations are -2%, 0%, 2%. Variance is $((-.02)^2+0^2+.02^2)/3=0.0002667$. Standard deviation is about 0.01633, or 1.633%."),
            _exercise("Proof", "Prove $\operatorname{Var}(X)=\mathbb E[X^2]-(\mathbb E[X])^2$ whenever the second moment exists.", "Let $\mu=\mathbb E[X]$. Expand: $\mathbb E[(X-\mu)^2]=\mathbb E[X^2-2\mu X+\mu^2]=\mathbb E[X^2]-2\mu\mathbb E[X]+\mu^2=\mathbb E[X^2]-\mu^2$."),
            _exercise("Intuition", "Two strategies both have expectation 0.2% per trade. Strategy A always returns 0.2%; B returns 10.2% or -9.8% equally. Explain why expectation alone cannot choose between them.", "Their centers match, but B has far greater variance, path risk, compounding drag, and estimation uncertainty. In real markets A's deterministic payoff would itself be suspicious and require an execution and leakage audit."),
        ),
    ),
    _chapter(
        "distributions", "Stochastics I", "Distributions, CDFs, and Quantiles",
        r"""
The distribution of $X$ tells us how probability is allocated. For discrete $X$,
the probability mass function is $p_X(x)=P(X=x)$. For a continuous model, a density
$f_X(x)$ satisfies $P(a<X\leq b)=\int_a^b f_X(x)\,dx$. A density value is not itself
a probability; probability is area.

Every random variable has a cumulative distribution function
$F_X(x)=P(X\leq x)$. It is nondecreasing, right-continuous, approaches zero on the
far left and one on the far right. A $q$-quantile is a value where the CDF reaches
$q$. The 5% return quantile describes a threshold at or below which the model places
about 5% of outcomes; it says nothing by itself about how bad the remaining tail is.

Important model families answer different questions. Bernoulli models one yes/no
trial; binomial counts successes; normal models symmetric continuous variation;
Student-$t$ permits heavier tails; exponential models memoryless waiting times;
Poisson counts events under a constant-rate independence model. Choosing a family
because it is familiar is not modeling. Ask what values are possible, how outcomes
are generated, whether time matters, and which assumptions can be checked.
""",
        "A distribution is the full probability model; moments and quantiles are summaries of it.",
        25,
        objectives=("Move between PMFs, densities, CDFs, and quantiles.", "Explain why density is not probability.", "Select a candidate model from the data-generating mechanism rather than visual resemblance."),
        exercises=(
            _exercise("Foundation", "For a fair ±1 wager, write the PMF and CDF explicitly.", "$p(-1)=p(1)=1/2$. The CDF is 0 for $x<-1$, 1/2 for $-1\le x<1$, and 1 for $x\ge1$."),
            _exercise("Model choice", "You count exchange outages per month. Name a starting model and two reasons it may fail.", "A Poisson count model is a starting point. It fails if the rate changes or outages cluster/depend on common infrastructure incidents; zero inflation may also matter."),
            _exercise("Hard", "Show that any CDF is nondecreasing and that $P(a<X\le b)=F(b)-F(a)$.", "If $a<b$, then $\{X\le a\}\subseteq\{X\le b\}$, so monotonicity of probability gives $F(a)\le F(b)$. Also $\{X\le b\}$ is the disjoint union of $\{X\le a\}$ and $\{a<X\le b\}$; subtract their probabilities."),
        ),
    ),
    _chapter(
        "joint_distributions", "Stochastics I", "Joint Laws, Covariance, and Dependence",
        r"""
Portfolio questions involve several random variables at once. A joint distribution
specifies probabilities for pairs $(X,Y)$. The marginal distribution of $X$ is
obtained by summing or integrating over all possible $Y$ values.

$X$ and $Y$ are independent when
$P(X\in A,Y\in B)=P(X\in A)P(Y\in B)$ for all suitable sets $A,B$. Independence is
stronger than zero correlation. Covariance is

$$\operatorname{Cov}(X,Y)=\mathbb E[(X-\mu_X)(Y-\mu_Y)]
=\mathbb E[XY]-\mathbb E[X]\mathbb E[Y],$$

and correlation is $\rho=\operatorname{Cov}(X,Y)/(\sigma_X\sigma_Y)$. Correlation
standardizes linear co-movement but misses nonlinear dependence. If $X$ is symmetric
around zero and $Y=X^2$, then $\operatorname{Cov}(X,Y)=0$ although $Y$ is completely
determined by $X$.

For portfolio return $R_p=\sum_iw_iR_i$,
$\operatorname{Var}(R_p)=\sum_i\sum_jw_iw_j\operatorname{Cov}(R_i,R_j)=w^\top\Sigma w$.
Diversification therefore depends on covariance and its stability, not ticker count.
""",
        "Correlation measures linear association; portfolio risk depends on the full, changing joint distribution.",
        28,
        objectives=("Define independence using events.", "Derive covariance and two-asset portfolio variance.", "Give an example of dependent but uncorrelated variables."),
        exercises=(
            _exercise("Calculation", "Two equal-weight assets each have volatility 20% and correlation 0.25. Calculate portfolio volatility.", "Variance is $.5^2(.2^2)+.5^2(.2^2)+2(.5)(.5)(.25)(.2)(.2)=0.025$. Volatility is $\sqrt{.025}\approx15.81\%$."),
            _exercise("Proof", "Prove independent square-integrable random variables have covariance zero.", "Independence gives $\mathbb E[XY]=\mathbb E[X]\mathbb E[Y]$. Substitute into $\operatorname{Cov}(X,Y)=\mathbb E[XY]-\mathbb E[X]\mathbb E[Y]$. The converse is false."),
            _exercise("Quant brainteaser", "A position is long volatility: $Y=X^2$ where market return $X$ is symmetric with mean zero. What is Corr$(X,Y)$ and why is a correlation dashboard misleading?", "$\mathbb E[X^3]=0$ by symmetry, so covariance and correlation are zero (when moments exist). Yet $Y$ is exactly determined by $X$; linear correlation misses the nonlinear exposure."),
        ),
    ),
    _chapter(
        "conditional_probability", "Stochastics II", "Conditional Probability and Bayes' Rule",
        r"""
Conditional probability restricts attention to cases where information $B$ is
known: $P(A\mid B)=P(A\cap B)/P(B)$ for $P(B)>0$. Rearranging gives the multiplication
rule $P(A\cap B)=P(A\mid B)P(B)$. Splitting the sample space into cases $B_i$ gives
the law of total probability: $P(A)=\sum_iP(A\mid B_i)P(B_i)$.

Bayes' rule reverses the condition:

$$P(B_j\mid A)=\frac{P(A\mid B_j)P(B_j)}{\sum_iP(A\mid B_i)P(B_i)}.$$

Suppose only 1% of strategy ideas contain a durable edge. A diagnostic flags 80%
of true edges but also flags 10% of no-edge ideas. Among 10,000 ideas, about 100
have an edge and 80 are flagged; 9,900 do not and 990 are flagged. A flagged idea
has posterior probability $80/(80+990)\approx7.5\%$, not 80%. The low base rate
dominates. This is why backtest selection requires skeptical priors and independent
evidence.
""",
        "Evidence must be interpreted together with base rates; a convincing-looking test can still have low posterior reliability.",
        26,
        objectives=("Derive Bayes' rule from conditional probability.", "Solve base-rate problems with a probability tree or table.", "Relate selection among many strategies to skeptical prior probabilities."),
        exercises=(
            _exercise("Foundation", "A signal appears on 20% of days. A positive next-day return occurs on 55% of signal days and 48% otherwise. Find the unconditional positive-return probability.", "$0.55(0.20)+0.48(0.80)=0.494$."),
            _exercise("Bayes", "Using the same data, find the probability the signal appeared given a positive return.", "$P(S\mid+)=0.55(0.20)/0.494\approx0.2227$."),
            _exercise("Model critique", "Explain why treating a backtest p-value as the probability that the strategy has no edge is incorrect.", "A p-value is a probability of data at least this extreme under a specified null, not $P(null\mid data)$. The latter requires priors, an alternative model, and the selection process."),
        ),
    ),
    _chapter(
        "conditional_expectation", "Stochastics II", "Conditional Expectation: The Forecasting Object",
        r"""
Conditional expectation $\mathbb E[X\mid Y]$ is a function of known information $Y$
that averages $X$ within each information state. More generally,
$\mathbb E[X\mid\mathcal G]$ conditions on an information set $\mathcal G$. It is
the best mean-squared-error predictor of $X$ among functions measurable with that
information.

The tower property says
$\mathbb E[\mathbb E[X\mid\mathcal G]]=\mathbb E[X]$. If $\mathcal H\subseteq\mathcal G$,
then $\mathbb E[\mathbb E[X\mid\mathcal G]\mid\mathcal H]=\mathbb E[X\mid\mathcal H]$.
In words, average a detailed conditional forecast back to a coarser information
set and you recover the coarser forecast.

A trading signal claims that the conditional distribution of future return given
current information differs from the unconditional distribution. The real question
is not “did RSI work?” but “how did $R_{t+1}$ behave conditional on a causally
available feature vector, and was the difference stable after costs?”
""",
        "Forecasting is conditional expectation relative to an explicit information set, not pattern naming.",
        25,
        objectives=("Interpret conditional expectation as a random variable and predictor.", "Use the tower property.", "Describe a trading signal as a claim about a conditional distribution."),
        exercises=(
            _exercise("Calculation", "A regime variable is calm with probability 0.7 and stressed with probability 0.3. Expected strategy return is 0.2% and -0.5% respectively. Find unconditional expectation.", "$0.7(0.002)+0.3(-0.005)=-0.0001$, or -0.01%."),
            _exercise("Proof", "For discrete $Y$, prove $\mathbb E[\mathbb E[X\mid Y]]=\mathbb E[X]$.", "Sum over $y$: $\sum_y \mathbb E[X\mid Y=y]P(Y=y)=\sum_y\sum_x xP(X=x\mid Y=y)P(Y=y)=\sum_xx\sum_yP(X=x,Y=y)=\sum_xxP(X=x)$."),
            _exercise("Intuition", "A model predicts tomorrow's exact return poorly but predicts conditional volatility well. Can it still be useful?", "Yes. Conditional volatility can inform sizing, risk limits, option valuation, and execution even if conditional mean forecasts are weak. Utility depends on the decision problem."),
        ),
    ),
    _chapter(
        "expectation_variance", "Stochastics II", "Expectation, Variance, and Transformations",
        r"""
Expectation is linear: for constants $a,b$,
$\mathbb E[aX+bY]=a\mathbb E[X]+b\mathbb E[Y]$, whether or not $X$ and $Y$ are
independent. Variance is not linear. Instead,

$$\operatorname{Var}(aX+bY)=a^2\operatorname{Var}(X)+b^2\operatorname{Var}(Y)
+2ab\operatorname{Cov}(X,Y).$$

For independent $X_i$, covariance terms vanish and
$\operatorname{Var}(\sum_iX_i)=\sum_i\operatorname{Var}(X_i)$. This explains the
$\sqrt n$ scale of independent accumulated noise: standard deviation grows as
$\sqrt n$, not $n$.

For a transformation $g(X)$, generally $\mathbb E[g(X)]\neq g(\mathbb E[X])$.
Jensen's inequality says $g(\mathbb E[X])\leq\mathbb E[g(X)]$ for convex $g$;
the direction reverses for concave functions. Since logarithm is concave,
$\mathbb E[\log(1+R)]\leq\log(1+\mathbb E[R])$. Volatile returns reduce typical
compound growth even when arithmetic expectation is unchanged.
""",
        "Linearity, covariance, and nonlinear transformations explain why diversification and compounding cannot be read from average returns alone.",
        27,
        objectives=("Apply linearity of expectation without assuming independence.", "Derive variance of a weighted sum.", "Use Jensen's inequality to explain volatility drag."),
        exercises=(
            _exercise("Foundation", "Trade returns are 2% and -1% with equal probability. Find $E[R]$, $E[R^2]$, and Var$(R)$.", "$E[R]=0.005$. $E[R^2]=(0.0004+0.0001)/2=0.00025$. Variance is $0.00025-0.005^2=0.000225$."),
            _exercise("Portfolio", "Derive the variance of $wX+(1-w)Y$.", "$w^2\sigma_X^2+(1-w)^2\sigma_Y^2+2w(1-w)\operatorname{Cov}(X,Y)$ by expanding the centered square and applying expectation."),
            _exercise("Proof", "Prove Jensen's inequality for a two-point distribution and convex $g$.", "For $P(X=x)=p$ and $P(X=y)=1-p$, convexity is exactly $g(px+(1-p)y)\le pg(x)+(1-p)g(y)$, which is $g(E[X])\le E[g(X)]$."),
        ),
    ),
    _chapter(
        "law_large_numbers", "Stochastics II", "Why Averages Stabilize: The Law of Large Numbers",
        r"""
Let $X_1,X_2,\ldots$ be independent and identically distributed with finite mean
$\mu$ and variance $\sigma^2$. The sample mean is
$\bar X_n=n^{-1}\sum_{i=1}^nX_i$. It has
$\mathbb E[\bar X_n]=\mu$ and $\operatorname{Var}(\bar X_n)=\sigma^2/n$.

Chebyshev's inequality states
$P(|Y-\mathbb E[Y]|\geq\varepsilon)\leq\operatorname{Var}(Y)/\varepsilon^2$.
Apply it to $\bar X_n$:

$$P(|\bar X_n-\mu|\geq\varepsilon)\leq
\frac{\sigma^2}{n\varepsilon^2}\longrightarrow0.$$

This proves the **weak law of large numbers** under these assumptions: the sample
mean converges in probability to $\mu$. It does not say a finite sample is close,
that losses cannot cluster, or that the next observation approaches the mean.
Trading returns may not be identically distributed, independent, or finite-variance.
More rows are not automatically more evidence when trades overlap or regimes shift.
""",
        "The law of large numbers is an assumption-dependent convergence result, not a guarantee that a live edge will reveal itself quickly.",
        30,
        objectives=("Distinguish convergence in probability from pointwise certainty.", "Prove the weak law using Chebyshev's inequality.", "Audit independence and identical-distribution assumptions in a backtest."),
        exercises=(
            _exercise("Calculation", "IID trade P&L has variance 4 dollars squared. Bound the probability that the mean of 100 trades differs from its expectation by at least $1 using Chebyshev.", "The bound is $4/(100\cdot1^2)=0.04$. It is conservative but distribution-free under the assumptions."),
            _exercise("Proof", "Derive Var$(\bar X_n)=\sigma^2/n$ for independent identically distributed variables.", "Variance of the sum is $n\sigma^2$ by independence. Scaling by $1/n$ multiplies variance by $1/n^2$, leaving $\sigma^2/n$."),
            _exercise("Model critique", "A strategy makes 5,000 trades, but each signal remains active for 100 overlapping bars. Why is 5,000 a misleading sample size?", "Outcomes share most underlying price moves and are strongly dependent. Effective independent information can be far smaller; validation should use nonoverlapping units, clustered errors, or dependence-aware methods."),
        ),
    ),
    _chapter(
        "central_limit_theorem", "Stochastics II", "The Central Limit Theorem, With Proof",
        r"""
For IID random variables with mean $\mu$ and finite nonzero variance $\sigma^2$,
the Lindeberg-Levy central limit theorem states

$$Z_n=\frac{\sum_{i=1}^nX_i-n\mu}{\sigma\sqrt n}
=\frac{\sqrt n(\bar X_n-\mu)}{\sigma}
\xrightarrow{d}N(0,1).$$

It says the **standardized sum's distribution** approaches a standard normal. It
does not say the original observations become normal, and it is asymptotic rather
than an error guarantee for a chosen $n$.

**Proof using characteristic functions.** Standardize one observation as
$Y=(X-\mu)/\sigma$, so $E[Y]=0$ and $E[Y^2]=1$. Its characteristic function
$\varphi_Y(t)=E[e^{itY}]$ has the Taylor expansion
$\varphi_Y(t)=1-t^2/2+o(t^2)$ as $t\to0$. For
$S_n=(Y_1+\cdots+Y_n)/\sqrt n$, independence gives

$$\varphi_{S_n}(t)=\left[\varphi_Y(t/\sqrt n)\right]^n
=\left[1-\frac{t^2}{2n}+o(1/n)\right]^n.$$

Take logarithms. Since $\log(1+u)=u+o(u)$,
$\log\varphi_{S_n}(t)\to-t^2/2$, hence
$\varphi_{S_n}(t)\to e^{-t^2/2}$. This is the characteristic function of
$N(0,1)$. Levy's continuity theorem therefore yields $S_n\xrightarrow dN(0,1)$.

The fair coin wager returns here: after $n$ plays, total profit is $2K-n$ with
$K\sim\operatorname{Binomial}(n,1/2)$. Its exact discrete standardized distribution
approaches normal. In trading, dependence, changing distributions, heavy tails,
selection, and transaction costs can make this approximation poor. A normal model
cannot predict the actual risk of live trading or rule out losses outside its model.
""",
        "The CLT normalizes sums under explicit assumptions; it neither makes market returns normal nor guarantees finite-sample tail accuracy.",
        40,
        core_lesson=r"""
The central limit theorem explains why bell-shaped distributions appear when many
small uncertain outcomes are added.

Let $X_1,\ldots,X_n$ be independent observations from the same distribution. Assume
each has mean $\mu$ and a finite, nonzero variance $\sigma^2$. Then

$$
\frac{\sqrt{n}(\bar X_n-\mu)}{\sigma}
\xrightarrow{d} N(0,1).
$$

Read this from the inside out. $\bar X_n-\mu$ is the error of the sample average.
Multiplying by $\sqrt n$ compensates for the fact that this error shrinks as the
sample grows. Dividing by $\sigma$ removes the original unit. The resulting
standardized error approaches a standard normal distribution.

Memorize what the theorem does **not** say. Individual returns do not become normal.
It does not guarantee a good approximation for a particular sample size. It also
requires assumptions that trading data often violate, especially independence and
a stable common distribution.
""",
        objectives=("State the CLT with its assumptions and mode of convergence.", "Reproduce the characteristic-function proof line by line.", "Explain precisely what the CLT does not imply for trading returns."),
        exercises=(
            _exercise("Foundation", "For IID returns with mean 0.1% and standard deviation 2%, approximate the probability that the mean of 100 returns is negative.", "The mean has approximate standard deviation $0.02/10=0.002$. Standardizing zero gives $(0-0.001)/0.002=-0.5$, so the approximation is $\Phi(-0.5)\approx0.3085$."),
            _exercise("Proof detail", "Justify the step $[1-t^2/(2n)+o(1/n)]^n\to e^{-t^2/2}$.", "Write the logarithm as $n\log(1+a_n)$ where $a_n=-t^2/(2n)+o(1/n)$. Since $a_n\to0$ and $\log(1+a_n)=a_n+o(a_n)$, the log tends to $-t^2/2$; exponentiate."),
            _exercise("Hard", "Construct a reason the IID finite-variance CLT may fail to justify a daily strategy's 99.9% loss quantile even with 10,000 observations.", "Possible answers include volatility regimes and serial dependence violating IID, infinite or poorly estimated tail variance, a changing strategy/universe, and slow tail convergence. The CLT describes central standardized sums asymptotically, not necessarily extreme quantiles of finite dependent samples."),
            _exercise("Intuition", "Does the CLT imply the average trade becomes more random or less random as $n$ grows? Reconcile your answer with the nondegenerate normal limit.", "The unscaled average concentrates: its variance is $\sigma^2/n$. Multiplying its error by $\sqrt n/\sigma$ magnifies that shrinking fluctuation, producing the nondegenerate standard normal limit."),
        ),
    ),
    _chapter(
        "estimators", "Statistical inference", "Samples, Estimators, Bias, and Standard Error",
        r"""
An **estimator** is a random variable computed from a sample; an **estimate** is its
realized numerical value. An estimator $\hat\theta$ is unbiased if
$E[\hat\theta]=\theta$, consistent if it converges to $\theta$, and efficient only
relative to a specified comparison class and model.

The sample mean $\bar X$ is unbiased for $\mu$. The variance estimator with divisor
$n$, $n^{-1}\sum(X_i-\bar X)^2$, is biased downward because the fitted mean consumes
one degree of freedom. Under IID sampling,
$S^2=(n-1)^{-1}\sum(X_i-\bar X)^2$ is unbiased for $\sigma^2$.

Standard deviation measures outcome dispersion. **Standard error** measures the
sampling dispersion of an estimator. For an IID mean, SE$(\bar X)=\sigma/\sqrt n$,
estimated by $S/\sqrt n$. Serial dependence requires autocovariance-aware or
clustered methods; blindly using $S/\sqrt n$ overstates precision.
""",
        "A reported statistic is itself uncertain; research must quantify the estimator's sampling behavior.",
        28,
        objectives=("Distinguish parameter, estimator, estimate, standard deviation, and standard error.", "Explain Bessel's correction.", "Identify when IID standard errors are invalid."),
        exercises=(
            _exercise("Calculation", "For observations 1, 2, 3, compute the sample mean and unbiased sample variance.", "$\bar x=2$. Squared deviations sum to 2, so $S^2=2/(3-1)=1$."),
            _exercise("Proof", "Show that the sample mean is unbiased when each observation has mean $\mu$.", "$E[\bar X]=E[n^{-1}\sum X_i]=n^{-1}\sum E[X_i]=n^{-1}n\mu=\mu$. Independence is not required for this equality."),
            _exercise("Quant judgment", "Daily returns show zero linear autocorrelation but clustered absolute returns. Is the IID standard error automatically valid?", "No. Zero sample linear autocorrelation is not independence; conditional heteroskedasticity and higher-order dependence can alter sampling uncertainty. Use diagnostics and dependence-robust inference."),
        ),
    ),
    _chapter(
        "confidence_tests", "Statistical inference", "Confidence Intervals and Hypothesis Tests",
        r"""
A 95% confidence procedure is designed so that, under repeated samples from the
assumed model, 95% of constructed intervals cover the fixed parameter. After one
interval is observed, frequentist theory does not say there is a 95% probability
the fixed parameter lies inside it.

For an approximately normal IID mean with known standard deviation,
$\bar X\pm1.96\sigma/\sqrt n$ is a 95% interval. With estimated variance and normal
data, use a Student-$t$ critical value. Dependence, skew, heavy tails, and selection
can invalidate the nominal coverage.

A p-value is the probability, under the null model, of data at least as incompatible
with the null as what was observed. It is not the probability that the null is true,
the probability results occurred by chance, or a measure of economic importance.
Type I error rejects a true null; Type II error misses a false null; power is the
probability of rejection under a specified alternative.
""",
        "Inference is a calibrated procedure under a model, not a certificate that an edge is real.",
        30,
        objectives=("Interpret confidence levels and p-values correctly.", "Distinguish statistical from economic significance.", "Explain Type I error, Type II error, and power."),
        exercises=(
            _exercise("Calculation", "A mean daily return estimate is 0.05% with standard error 0.03%. Give the approximate 95% normal interval.", "$0.05\%\pm1.96(0.03\%)$, approximately [-0.0088%, 0.1088%]. It includes zero."),
            _exercise("Interpretation", "A test reports p=0.03. List three statements it does not establish.", "It does not mean a 3% chance the null is true, a 97% chance the strategy works, or a 3% chance the result is due to randomness. It also does not establish economic size or out-of-sample validity."),
            _exercise("Hard", "Why is a confidence interval reported only for the best of 500 strategies generally too narrow?", "The ordinary interval conditions on one prespecified estimator, not selection of the maximum. Winner's curse and multiple testing shift the selected estimate upward; simultaneous or selection-aware inference and untouched validation are required."),
        ),
    ),
    _chapter(
        "shape", "Statistical inference", "Shape, Tails, and Order-Dependent Risk",
        r"""
Mean and variance do not determine most distributions. Skewness standardizes the
third central moment and describes asymmetry. Kurtosis standardizes the fourth
central moment and is sensitive to extreme observations. These estimates are
unstable in small samples and should be paired with empirical quantiles and plots.

Value at Risk at level $q$ is a loss quantile. Expected Shortfall averages losses
beyond that threshold and therefore describes tail severity, but both inherit model
and sampling error. A 99% empirical quantile from 250 daily observations is based
on only a few tail points.

Drawdown is path-dependent. If wealth is $W_t$, drawdown is
$D_t=W_t/\max_{s\le t}W_s-1$. Reordering the same set of returns leaves mean and
variance unchanged but can transform maximum drawdown. That is why path plots,
time under water, losing streaks, and exposure matter beside distribution summaries.
""",
        "Tail and path risk require more information than mean, variance, or a fitted normal curve.",
        28,
        objectives=("Explain skewness and kurtosis without equating them to predictions.", "Distinguish VaR from Expected Shortfall.", "Demonstrate why drawdown depends on return order."),
        exercises=(
            _exercise("Foundation", "Order returns +10%, -10%, -10% in two different ways and compare final wealth and maximum drawdown.", "Final wealth is identical because multiplication commutes: $1.1(0.9)(0.9)=0.891$. Maximum drawdown differs by ordering because the running peak differs."),
            _exercise("Tail reasoning", "Why is a normal 99.9% VaR particularly fragile for a short-volatility strategy?", "Negative skew, fat tails, volatility clustering, nonlinear exposure, and sparse crisis data contradict the stable normal model precisely where the estimate matters."),
            _exercise("Proof", "Show maximum drawdown cannot be recovered from the unordered empirical distribution of returns.", "Provide two permutations of the same returns with different running peaks and drawdowns. Since their empirical distributions match but drawdowns differ, no function of only that unordered distribution can determine drawdown."),
        ),
    ),
    _chapter(
        "zscore", "Statistical inference", "Z-Scores: Useful Coordinates, Dangerous Stories",
        r"""
Given a reference mean $\mu$ and standard deviation $\sigma>0$, the standardized
value is $Z=(X-\mu)/\sigma$. A z-score answers: how many reference standard deviations
above or below the reference mean is this observation?

It does not automatically answer how rare the observation is. The familiar 2.5%
upper tail at $z\approx1.96$ comes from a standard normal model. In a heavy-tailed
or skewed distribution, the probability can be very different. In a rolling signal,
$\mu_t$ and $\sigma_t$ are estimates; changing the window changes the coordinate
system. Including future data causes leakage.

For a mean-reversion hypothesis, first explain why the spread should have a stable
center, then test stationarity and structural breaks. A threshold such as $|z|>2$
is a decision parameter subject to multiple testing, not a natural law.
""",
        "A z-score standardizes relative to an estimated reference; probability and trade direction require additional assumptions.",
        24,
        objectives=("Calculate and invert z-scores.", "Separate standardization from a normal probability claim.", "Audit rolling z-scores for leakage and unstable baselines."),
        exercises=(
            _exercise("Foundation", "A spread has training mean 4 and standard deviation 1.5. Calculate the z-score at 7.", "$(7-4)/1.5=2$."),
            _exercise("Model choice", "A spread's variance increases with its level. What might you try before z-scoring it?", "Investigate a transformation such as log or percentage spread, a conditional volatility model, or regime-specific scaling. The choice must follow the mechanism and be fitted causally."),
            _exercise("Hard", "A researcher computes each historical z-score using the full-sample mean and variance. Explain the bias even though no future return appears directly in the signal.", "Future observations affect the center and scale used at earlier dates, so the feature contains future information. It can suppress historical extremes and alter entries; moments must be estimated only from data available then."),
        ),
    ),
    _chapter(
        "volatility", "Stochastic processes", "Volatility: From a Number to a Process",
        r"""
Volatility is not directly observed like a price. It is a property of a return
model that must be estimated. If returns $R_1,\ldots,R_n$ are treated as IID, a
basic estimate is the sample standard deviation. Annualizing daily volatility as
$\hat\sigma_{ann}=\hat\sigma_{day}\sqrt{252}$ follows from adding independent
variances; it is not a universal conversion law.

Markets show **volatility clustering**: large absolute returns tend to follow large
absolute returns. A simple conditional model is ARCH(1):

$$R_t=\sigma_t\epsilon_t,\qquad
\sigma_t^2=\omega+\alpha R_{t-1}^2,$$

where $E[\epsilon_t]=0$ and Var$(\epsilon_t)=1$. GARCH(1,1) adds persistence:

$$\sigma_t^2=\omega+\alpha R_{t-1}^2+\beta\sigma_{t-1}^2.$$

If $\alpha+\beta<1$, the formal long-run variance is
$\omega/(1-\alpha-\beta)$. Parameters near one imply slow decay of volatility
shocks. The model can still miss jumps, leverage effects, structural breaks, and
liquidity feedback.

ATR measures candle ranges in price units; realized volatility aggregates intraday
squared returns; implied volatility is backed out from option prices under a pricing
model. They are related but not interchangeable. A strategy should say which
volatility concept matters, how it is estimated causally, and how estimation error
affects sizing. No volatility model can predict all risk in real trading: events
outside its history, market closure, gaps, and changing liquidity remain.
""",
        "Volatility is a time-varying latent quantity whose estimate and model assumptions directly affect risk decisions.",
        34,
        objectives=("Derive square-root-of-time scaling and state its assumptions.", "Explain volatility clustering and a GARCH recursion.", "Distinguish historical, realized, range-based, and implied volatility."),
        exercises=(
            _exercise("Foundation", "Daily volatility is 1.5%. Under IID scaling, estimate 20-day volatility.", "$0.015\sqrt{20}\approx0.0671$, or 6.71%. The calculation is conditional on stable independent variance."),
            _exercise("Calculation", "For GARCH(1,1) with omega=0.000002, alpha=0.08, beta=0.90, calculate the long-run variance and volatility.", "Variance is $0.000002/(1-0.08-0.90)=0.0001$; volatility is $\sqrt{0.0001}=1\%$ per modeled period."),
            _exercise("Proof", "Derive the long-run GARCH variance under covariance stationarity.", "Take unconditional expectations: $v=\omega+\alpha E[R_{t-1}^2]+\beta v$. Because $E[R^2]=E[\sigma^2]E[\epsilon^2]=v$, solve $v(1-\alpha-\beta)=\omega$."),
            _exercise("Model choice", "An intraday execution strategy loses during abrupt liquidity gaps. Should ATR, close-to-close volatility, or a richer model be the sole risk input?", "None should be the sole input. Gap and liquidity risk require high-frequency ranges, spread/depth measures, event scenarios, and hard exposure limits; a smooth historical volatility estimate can miss the mechanism."),
        ),
    ),
    _chapter(
        "stochastic_processes", "Stochastic processes", "Processes, Filtrations, and Information",
        r"""
A stochastic process $(X_t)_{t\ge0}$ is a family of random variables indexed by
time. A **filtration** $(\mathcal F_t)$ is an increasing sequence of information
sets: $\mathcal F_s\subseteq\mathcal F_t$ for $s\le t$. A process is adapted when
$X_t$ is known at time $t$. This language makes look-ahead bias precise: a trading
decision at $t$ must be measurable with respect to $\mathcal F_t$.

Strict stationarity means every finite joint distribution is invariant under a
time shift. Weak stationarity requires constant mean and autocovariance depending
only on lag. Neither should be assumed from a flat-looking chart. Autocovariance
$\gamma(k)=\operatorname{Cov}(X_t,X_{t-k})$ and autocorrelation
$\rho(k)=\gamma(k)/\gamma(0)$ summarize linear serial dependence.

Market returns can have weak return autocorrelation yet strong dependence in
$|R_t|$ or $R_t^2$, producing volatility clustering. Structural breaks mean the
law itself changes. A model is a local approximation whose failure modes must be
monitored, not a timeless description of price.
""",
        "Time-series rigor begins by stating what information exists at each decision time and which distributional properties are assumed stable.",
        30,
        objectives=("Define a stochastic process, filtration, and adapted process.", "Distinguish strict and weak stationarity.", "Use information sets to identify look-ahead bias."),
        exercises=(
            _exercise("Foundation", "Is tomorrow's close $P_{t+1}$ measurable with respect to today's market information $\mathcal F_t$?", "No, unless the model degenerately assumes it is already known. A trading rule using it at time $t$ is anticipative and leaks."),
            _exercise("Calculation", "For an AR(1) model $X_t=\phi X_{t-1}+\epsilon_t$ with $|\phi|<1$ and innovation variance $\sigma_\epsilon^2$, derive stationary variance.", "Taking variance and using innovation independence gives $\gamma(0)=\phi^2\gamma(0)+\sigma_\epsilon^2$, hence $\gamma(0)=\sigma_\epsilon^2/(1-\phi^2)$."),
            _exercise("Model choice", "Returns have little autocorrelation but squared returns have persistent autocorrelation. Which modeling direction is motivated?", "A conditional heteroskedastic model such as ARCH/GARCH or a realized-volatility approach, rather than an autoregression of the return mean alone."),
        ),
    ),
    _chapter(
        "martingales", "Stochastic processes", "Random Walks, Martingales, and Optional Stopping",
        r"""
A process $(M_t)$ is a martingale with respect to $(\mathcal F_t)$ when it is
integrable, adapted, and $E[M_{t+1}\mid\mathcal F_t]=M_t$. Given current information,
its expected next change is zero. This does not mean paths are flat or riskless.

The symmetric random walk $S_n=\sum_{i=1}^nX_i$ with independent fair $\pm1$
increments is a martingale. Betting systems do not create expectation merely by
changing stakes after losses. Optional stopping theorems formalize this under
conditions such as bounded stopping times or suitable integrability. Ignoring the
conditions produces famous errors: unlimited doubling requires unlimited capital,
permits unbounded loss, and can have an ill-behaved stopping time.

A discounted asset price being modeled as a martingale is a model statement tied
to an information set and probability measure. It does not say all markets are
perfect or no conditional patterns can exist after costs.
""",
        "A martingale formalizes zero conditional drift; stopping or sizing rules cannot be assumed to manufacture expectation.",
        32,
        objectives=("State the martingale definition.", "Prove a fair random walk is a martingale.", "Explain why optional stopping requires conditions."),
        exercises=(
            _exercise("Proof", "Prove the fair random walk is a martingale for its natural filtration.", "$S_{n+1}=S_n+X_{n+1}$. Since $S_n$ is known at $n$ and the independent increment has conditional mean zero, $E[S_{n+1}|\mathcal F_n]=S_n$."),
            _exercise("Brainteaser", "Why does doubling a $1 fair bet after every loss not guarantee a safe $1 profit?", "A finite bankroll permits a catastrophic losing streak; with unbounded credit, stake and potential loss are unbounded. Standard optional-stopping conclusions require conditions the strategy violates."),
            _exercise("Hard", "Give a bounded stopping-time proof that $E[M_\tau]=E[M_0]$ for a martingale and $\tau\le N$.", "Write $M_\tau=M_0+\sum_{k=1}^N(M_k-M_{k-1})1_{\{\tau\ge k\}}$. The indicator is $\mathcal F_{k-1}$-measurable. Each expected increment term is zero by conditional expectation, so expectations are equal."),
        ),
    ),
    _chapter(
        "stochastics_capstone", "Stochastic processes", "Stochastics Capstone: Model, Derive, Challenge",
        r"""
You now have enough language to formulate a quantitative question without hiding
uncertainty behind an indicator name. Choose one trading outcome: next-day return,
trade P&L, drawdown, volatility, fill time, or event count.

Write the sample space and random variable. State the information set available at
the decision. Propose a distribution or stochastic-process model and list every
assumption: support, dependence, stationarity, moments, and parameter stability.
Derive at least one expectation and variance result. Construct an estimator and
its uncertainty. State whether an LLN or CLT argument applies and justify each
condition rather than naming the theorem.

Finally, attack the model. Identify a structural break, tail event, dependence
pattern, data defect, selection mechanism, and live execution effect it omits.
Compare model-implied probabilities with empirical frequencies on untouched data.
The goal is not to certify the model as true. The goal is to know exactly what it
says, why it is useful, and where relying on it could lose money.
""",
        "Professional modeling combines formal derivation with an equally rigorous account of why the model can fail.",
        45,
        objectives=("Formulate a market question as a probability model.", "Connect assumptions to theorems and estimators.", "Defend and falsify the same model."),
        exercises=(
            _exercise("Applied", "Model daily limit-order fill as a random variable. Specify at least two competing model families and the evidence that would distinguish them.", "A Bernoulli model handles fill by deadline; survival/time-to-event models handle duration and censoring; a point-process or queue model can represent arrivals. Compare calibration by time, covariates, censoring behavior, and dependence across orders."),
            _exercise("Proof portfolio", "Choose and fully prove one result used in your model: total probability, variance decomposition, weak LLN, the IID CLT lemma, or bounded optional stopping.", "A valid solution states assumptions, defines every object, justifies each equality, and identifies the exact line that fails when a key trading-data assumption is removed."),
            _exercise("Research defense", "A backtest has Sharpe 2.1 over 800 daily observations. Write ten questions that must be answered before interpreting it as evidence.", "Questions should cover chronology, universe and survivorship, costs and fills, trial count, dependence, nonstationarity, tail shape, estimator uncertainty, benchmark, parameter stability, influential periods, and untouched replication. Sharpe alone answers none of them."),
        ),
    ),
]


INTUITIVE_MARKET_FOUNDATIONS = [
    _chapter(
        "order_book_ladder", "Market foundations", "The Price Ladder",
        r"""
Imagine an auction that never closes. On the left is a line of people who want to
buy. One offers $99.90, another $99.80, another $99.70. On the right is a line of
people who want to sell. One asks $100.10, another $100.20, another $100.30. Place
those offers on a vertical price ladder and you have the basic intuition for an
**order book**.

The highest price currently offered by a buyer is the **best bid**. The lowest
price currently accepted by a seller is the **best ask**. In our example they are
$99.90 and $100.10. Nobody has agreed yet: the most eager buyer still offers less
than the cheapest seller will accept. The distance between them is the **bid-ask
spread**:

$$\text{spread}=\text{best ask}-\text{best bid}=100.10-99.90=0.20.$$

This corrects a common misunderstanding: a bid is a proposed buying price, an ask
is a proposed selling price, and the spread is the gap between the best displayed
offers. It is not the event of one order being below another.

Suppose you refuse to pay more than $99.80. You can place a **buy limit order** at
$99.80 and join that rung of the ladder. You control the maximum price, but nobody
has to sell to you. Suppose instead that buying now matters more than the precise
price. A **market buy order** takes the cheapest available asks. If you want more
shares than exist at $100.10, the order continues to $100.20 and perhaps $100.30.
Your average fill is then worse than the first displayed ask. That movement through
the ladder is one source of **slippage**.

The ladder is not stationary. Orders arrive, trade, and are cancelled. Some
liquidity is hidden; venues can be fragmented; displayed size can disappear when
conditions change. Therefore a historical candle cannot tell us the entire ladder
that a real order would have encountered.

**From mechanism to research idea.** A large market order consumes several rungs.
One might hypothesize that unusually thin displayed depth predicts greater short-run
price impact. That is testable: define depth before the order, measure subsequent
impact, include spread and fees, and compare with otherwise similar periods. The
ladder gives us a mechanism; it does not yet give us a profitable strategy.
""",
        "An order book is a changing ladder of buying and selling intentions; execution depends on both price and available size.",
        26,
        objectives=(
            "Draw a six-rung order book and identify the best bid, best ask, and spread.",
            "Explain why a market order can fill at several prices while a limit order may not fill.",
            "Turn the idea of thin depth into a falsifiable research question without claiming it must be profitable.",
        ),
        exercises=(
            _exercise("Foundation", "Bids are 99.80 for 40 shares and 99.70 for 100. Asks are 100.00 for 30 and 100.10 for 80. Find the spread.", "The best bid is 99.80 and best ask is 100.00, so the spread is $0.20."),
            _exercise("Walk the ladder", "A market buy for 70 shares reaches this book. Ignoring fees, list the fills and calculate average price.", "It buys 30 at 100.00 and 40 at 100.10. Average price is $(30(100)+40(100.10))/70\approx100.0571$."),
            _exercise("Research design", "Design a test of whether thin ask-side depth predicts larger five-minute upward impact.", "Define depth using only pre-trade snapshots, define impact against a benchmark midprice, control for order size and volatility, preserve chronology, include fees and spread, and reserve later data for validation."),
        ),
    ),
    _chapter(
        "market_basics", "Market foundations", "What Is a Market?",
        r"""
You probably already have an intuitive idea of a market: people want to buy
something and other people want to sell it. Let us keep those two observations and
build upward.

1. Different people are willing to buy the same asset at different prices.
2. Different people are willing to sell the same asset at different prices.

Once millions of participants and enormous amounts of capital interact, rules and
infrastructure are needed to receive orders, rank them, match compatible orders,
record trades, manage collateral, and resolve failures. “The market” is therefore
not one person or one price. It is a system of venues, participants, contracts,
information, and matching rules through which ownership and risk are transferred.

Most electronic participants do not negotiate personally. They submit orders to a
venue or broker. A trade occurs when compatible buying and selling instructions can
be matched. The last traded price tells us where one match occurred; it does not
tell us what every participant thinks the asset is worth.

That distinction matters because **fair value is not directly observable**. Imagine
a stock trading near $100. News arrives. Some participants now estimate its value
near $97, others near $102, and many have no valuation at all: they may be hedging,
liquidating, tracking an index, or reacting mechanically. Price discovery is the
process through which these competing needs interact. We should not label $100 the
“real value” and then call every move away from it an inefficiency. A researchable
claim needs an observable reference and a reason it should contain information.

**A first strategy hypothesis.** Suppose scheduled index rebalancing creates urgent
selling near the close. The mechanism suggests temporary price pressure rather than
new fundamental information. We could test whether affected stocks subsequently
revert relative to matched unaffected stocks. Notice the chain: participant need,
order pressure, observable prediction, comparison group. That is stronger than
seeing a bounce on a chart and inventing a story afterward.
""",
        "A market is a rule-governed process for transferring assets and risk; prices emerge from competing orders, not from an observable true value.",
        25,
        objectives=(
            "Explain why the last price is a transaction, not a universal valuation.",
            "Name several reasons someone trades besides believing an asset is mispriced.",
            "Build a mechanism-to-prediction chain for a market event.",
        ),
        exercises=(
            _exercise("Explain it back", "Starting only with willing buyers and willing sellers, explain why a matching venue and priority rules are necessary.", "A complete answer covers incompatible prices, limited quantity, simultaneous orders, ordering priority, trade recording, and the need for consistent rules."),
            _exercise("Intuition", "A pension fund sells a stock it still considers attractive because the stock left its benchmark. Is its sale evidence that fair value fell?", "Not necessarily. The order may be constraint-driven rather than informational. This can motivate a hypothesis, but it does not prove temporary pressure or future reversal."),
            _exercise("Hard", "Write an empirical design separating temporary index-rebalance pressure from company-specific bad news.", "Use preannounced membership changes, matched controls, event windows, market and sector adjustment, volume and spread data, post-event reversal, causal timestamps, costs, and an untouched later sample."),
        ),
    ),
    _chapter(
        "stops_and_sweeps", "Market foundations", "Stops, Liquidity Sweeps, and Forced Urgency",
        r"""
Return to the ladder. Suppose many traders bought near $100 and decided they no
longer want the position if price falls through $97. They place stop-loss
instructions with their brokers.

A stop order is commonly **dormant until its trigger is reached**. Before that
moment it is not simply a visible ask resting at $97. Once triggered, a stop-market
sell usually becomes an urgent market order; a stop-limit becomes a limit order and
may remain unfilled. Exact behavior depends on venue and broker rules.

Now imagine bids at $97.00, $96.95, and $96.90. If many sell stops trigger together,
their urgent orders may consume the $97.00 bids and continue down the ladder. This
is not because “nobody bids below $97”; lower bids may exist, but there may be too
little buying quantity at each rung. A market stop prioritizes getting out, so its
fill can be far below the trigger. A gap can skip $97 entirely. Stop-loss orders
limit a decision rule, not the maximum possible loss.

Traders often call a rapid move through a visible level a **liquidity sweep**. The
label is descriptive, not a complete explanation. The move may reflect clustered
stops, an aggressive informed seller, liquidation, news, thin depth, or several
forces together. It also need not be inefficient. Price may rebound because urgent
flow is exhausted, or continue because information changed value estimates.

**Turn the story into rules.** A falsifiable “sweep and reclaim” hypothesis might
require price to trade below the previous 20-bar low, close back above that level,
show unusually wide range or volume, and enter only on the following candle. The
test must include the spread and the adverse fills expected during precisely these
fast markets. Compare against ordinary breaks that do not reclaim. Test continuation
as the rival hypothesis. If we test only the version that happened to work, the
story becomes a tool for overfitting.
""",
        "Clustered urgent orders can consume several price levels, but a sweep is an observation whose cause and aftermath must be tested rather than assumed.",
        30,
        objectives=(
            "Explain the difference between a stop trigger, stop-market order, and stop-limit order.",
            "Walk through how urgent selling consumes bid depth and creates slippage.",
            "Write both reversal and continuation hypotheses for a sweep.",
        ),
        exercises=(
            _exercise("Walk the ladder", "After a stop triggers, a market sell for 120 shares meets bids of 50 at 97.00, 40 at 96.90, and 100 at 96.70. Find the fills and average price.", "It sells 50 at 97.00, 40 at 96.90, and 30 at 96.70. Average is $(50(97)+40(96.9)+30(96.7))/120\approx96.8833$, below the trigger."),
            _exercise("Spot the error", "A researcher says every break below yesterday's low is stop hunting and therefore must reverse. Identify at least four unsupported steps.", "The researcher does not observe stop locations, identify the aggressor, establish manipulation, show that flow is temporary, or justify inevitable reversal. News and informed trading are rival explanations."),
            _exercise("Strategy laboratory", "Specify a causal sweep-and-reclaim test, including entry time, invalidation, costs, comparator, and one anti-overfitting rule.", "One valid design detects a prior-low break and same-bar close reclaim, enters next open, exits at a fixed horizon or causal invalidation, applies stressed spread/slippage, compares non-reclaimed breaks, and freezes thresholds before the test period."),
        ),
    ),
    _chapter(
        "candles_erase_paths", "Market foundations", "A Candle Is a Compressed Story",
        r"""
Assume a one-hour candle opens at $100, reaches a high of $105, a low of $95, and
closes at $102. One possible path is $100\rightarrow105\rightarrow95\rightarrow102$.
Another is $100\rightarrow95\rightarrow105\rightarrow102$. Both produce the same
OHLC candle. If a strategy has a take-profit at $104 and stop at $96, the order of
events changes the trade outcome, but the candle does not reveal that order.

Volume adds the amount traded but not who initiated each trade, the complete order
book, hidden liquidity, cancellations, or your queue position. A candle is useful
compression, not a recording of everything that happened.

This leads directly to backtest discipline. A strategy that observes the close
cannot normally fill at that same close unless a realistic auction or execution
rule makes it possible. Competing intrabar exits require finer data or a documented
conservative convention. Limit orders require fill assumptions; merely touching a
price does not guarantee your order was reached in the queue.

**Strategy consequence.** Before testing a pattern, draw two different intrabar
paths consistent with the same candle. If they imply different fills, the data are
too coarse to determine the result. Change the strategy timing, obtain finer data,
or report a range of outcomes under alternative assumptions.
""",
        "OHLCV candles discard path and queue information, so backtest precision cannot exceed the data's precision.",
        24,
        objectives=(
            "Construct two price paths that share one OHLC candle.",
            "Explain why a touched limit price does not guarantee a fill.",
            "Choose a defensible response when intrabar event order is unknown.",
        ),
        exercises=(
            _exercise("Foundation", "Construct two paths for O=50, H=55, L=48, C=52 with opposite ordering of high and low.", "$50\to55\to48\to52$ and $50\to48\to55\to52$ are both consistent."),
            _exercise("Backtest audit", "A long trade has stop 48 and target 54 during that candle. Why can OHLC not identify the result?", "Both levels traded, but the path determines which occurred first. A conservative rule, finer data, or an ambiguous-outcome range is required."),
            _exercise("Model choice", "A strategy depends on ten-second reactions after a sweep, but only hourly candles are available. What should the researcher do?", "Do not infer ten-second execution from hourly bars. Obtain event/order-book data, redesign the rule to hourly decisions, or reject the test as unidentified."),
        ),
    ),
    _chapter(
        "returns", "Market foundations", "Returns: Why Plus Ten and Minus Ten Do Not Cancel",
        r"""
Suppose $100 grows by 10%. You now have $110. If it then falls by 10%, the loss is
10% of $110, or $11, leaving $99. The percentages look symmetric, but they act on
different starting amounts. This is the first reason a list of average returns can
mislead.

For price $P_t$, the **simple return** is
$R_t=P_t/P_{t-1}-1$. Wealth compounds as
$W_n=W_0\prod_{t=1}^n(1+R_t)$. The continuously compounded or **log return** is
$G_t=\log(P_t/P_{t-1})=\log(1+R_t)$. Log returns add through time because logarithms
turn products into sums:

$$\sum_{t=1}^nG_t=\log(P_n/P_0).$$

Simple returns are natural for account gains and cross-sectional portfolios. Log
returns are convenient for time aggregation and statistical models. They are not
interchangeable for large moves, and log return is undefined after a total loss.

**Strategy consequence.** A backtest should show the compounded equity path, not
multiply average return by trade count. It should also state whether overlapping
positions share capital. A 50% loss requires a 100% gain to recover because the
recovery begins from half the capital.
""",
        "Returns act multiplicatively on wealth; arithmetic averages do not determine the final account value.",
        26,
        objectives=(
            "Explain with dollars why +10% followed by -10% produces a loss.",
            "Derive multi-period simple return from a product and log return from a sum.",
            "Choose simple or log returns for a stated research task and defend the choice.",
        ),
        exercises=(
            _exercise("Foundation", "Calculate wealth after returns +10%, -10%, and +5% starting from $100.", "$100(1.10)(0.90)(1.05)=103.95$."),
            _exercise("Derivation", "Prove that summed log returns equal the log total growth ratio.", "$\sum_t\log(P_t/P_{t-1})=\log\prod_t(P_t/P_{t-1})=\log(P_n/P_0)$ because intermediate prices cancel."),
            _exercise("Brainteaser", "Can an asset have positive average simple return over two periods while ending below its start? Give an example.", "Yes. +50% and -40% average to +5%, but wealth becomes $1.5(0.6)=0.9$, a 10% loss."),
        ),
    ),
    _chapter(
        "long_short", "Market foundations", "Positions, Leverage, and the Meaning of Exposure",
        r"""
Buying one share at $100 gives you a **long** position: a $1 price rise gains $1 and
a $1 fall loses $1. A short position reverses that local relationship, but it is
not simply “long with a minus sign.” Shares may need to be borrowed; borrow fees
and recalls matter; loss can exceed the initial proceeds because price has no fixed
upper bound.

**Notional exposure** is quantity times price. If a $10,000 account owns $20,000 of
stock, gross leverage is 2. A 10% asset loss is roughly a 20% equity loss before
costs. Margin rules can force liquidation, so being correct eventually does not
guarantee survival.

For several positions, gross exposure adds absolute notionals while net exposure
keeps signs. Long $100 of one bank and short $100 of another has zero net exposure
but $200 gross exposure. It is still exposed to the difference between the banks,
borrow conditions, gaps, and correlation breakdown.

**Strategy consequence.** Backtests must size positions through one shared capital
ledger. Testing every trade as if it independently owns the full account creates
capital that did not exist. Stress the portfolio when supposedly hedged positions
move together and liquidity disappears.
""",
        "Exposure describes how market moves reach equity; low net exposure does not mean low risk.",
        24,
        objectives=(
            "Translate quantity and price into notional exposure and approximate equity impact.",
            "Explain why a short has asymmetric operational and loss risks.",
            "Distinguish gross exposure, net exposure, and economic factor exposure.",
        ),
        exercises=(
            _exercise("Foundation", "A $25,000 account holds $40,000 long and $15,000 short. Calculate gross and net notional exposure and each as a multiple of equity.", "Gross is $55,000 or 2.2x equity. Net is $25,000 long or 1.0x equity."),
            _exercise("Stress", "Both positions lose 8% because the long falls and the short rises. Approximate portfolio loss.", "Loss is 8% of both absolute notionals: $0.08(40,000+15,000)=$4,400, or 17.6% of equity before costs."),
            _exercise("Research audit", "Explain why independently backtesting five overlapping strategies at 100% capital each overstates implementable performance.", "They compete for the same cash and margin. A portfolio simulation must resolve simultaneous positions, combined leverage, correlated losses, and order priority."),
        ),
    ),
    _chapter(
        "costs", "Market foundations", "The Small Frictions That Eat Small Edges",
        r"""
Suppose a strategy earns 0.08% before costs each time it trades. The number looks
positive. But entering costs half the spread, exiting costs another half, the broker
charges fees, and fast orders slip through the ladder. If round-trip friction is
0.10%, the profitable-looking strategy loses money.

Write a **friction ledger** before looking at the final result. Include commissions,
bid-ask spread, slippage, market impact, financing, borrow fees, funding payments,
tax assumptions where relevant, and missed fills. Some costs are state-dependent:
spreads and impact often worsen during volatile moments when a stop or signal is
most urgent.

Turnover measures how much capital is traded. If a strategy repeatedly trades a
tiny estimated edge, cost-model error can be larger than the edge. Capacity adds
another problem: a rule that works with $1,000 may move its own execution price at
$100 million.

**Strategy consequence.** Run baseline, doubled-cost, and stressed-liquidity cases.
Delay entry by one bar and remove the best few fills. If the conclusion disappears,
the honest finding is that the idea requires an execution advantage not yet shown.
That is useful research, not failure.
""",
        "A gross statistical pattern becomes a strategy only after realistic and stressed implementation costs.",
        24,
        objectives=(
            "Build a complete round-trip friction ledger.",
            "Explain why costs depend on urgency, liquidity, and strategy size.",
            "Design stress tests that reveal whether the edge is smaller than cost uncertainty.",
        ),
        exercises=(
            _exercise("Foundation", "A trade earns 12 basis points gross. Commission is 1 bp per side, half-spread is 3 bp per side, and slippage is 2 bp per side. Find net return.", "Round-trip cost is $2(1+3+2)=12$ bp, so modeled net return is 0 bp."),
            _exercise("Capacity", "Why might doubling order size more than double market-impact cost?", "Available size is limited at the best prices. Larger orders consume deeper rungs, and impact can be nonlinear while other participants react."),
            _exercise("Research design", "Write a three-scenario cost stress for a sweep strategy.", "Use observed calm-period spread/slippage as baseline, a volatile-period conditional estimate as realistic stress, and an extreme multiplier plus missed fills as severe stress; keep all choices fixed on the test set."),
        ),
    ),
]


_market_start = next(i for i, chapter in enumerate(EDUCATION_CHAPTERS) if chapter["id"] == "market_basics")
_market_end = next(i for i, chapter in enumerate(EDUCATION_CHAPTERS) if chapter["id"] == "random_variables")
EDUCATION_CHAPTERS[_market_start:_market_end] = INTUITIVE_MARKET_FOUNDATIONS


_math_start = next(i for i, chapter in enumerate(EDUCATION_CHAPTERS) if chapter["id"] == "random_variables")
_math_end = next(i for i, chapter in enumerate(EDUCATION_CHAPTERS) if chapter["id"] == "signals")
EDUCATION_CHAPTERS[_math_start:_math_end] = STOCHASTICS_CHAPTERS

# Every non-mathematics chapter also ends in active recall and application. The
# detailed stochastic chapters provide bespoke calculations and proofs; these
# prompts prevent the broader trading chapters from becoming passive headlines.
for _course_chapter in EDUCATION_CHAPTERS:
    if not _course_chapter["objectives"]:
        _course_chapter["objectives"] = [
            f"Describe the central idea behind {_course_chapter['title'].lower()} in plain language.",
            "Build a concrete trading-research example from the mechanism.",
            "Name the assumptions, a rival explanation, and a realistic failure mode.",
        ]
    if not _course_chapter["exercises"]:
        _course_chapter["exercises"] = [
            _exercise(
                "Explain it back",
                f"Explain {_course_chapter['title'].lower()} to a colleague in five sentences. "
                "Define the central term, give an example, and state one limitation.",
                f"A complete answer defines the idea precisely, connects it to an observable "
                f"decision, and includes this central constraint: {_course_chapter['takeaway']}",
            ),
            _exercise(
                "Applied research",
                "Create a small trading example where this concept changes a backtest decision. "
                "List the data needed, the rule being compared, and the evidence that would make you reject it.",
                "A strong solution names causal data, a falsifiable before/after rule, a benchmark, "
                "costs, an evaluation sample, and a rejection threshold chosen before seeing the result.",
            ),
        ]


REFERENCE_ENTRIES = [
    {
        "name": name,
        "kind": "course concept",
        "signature": formula,
        "description": description,
        "usage": usage,
    }
    for name, formula, description, usage in [
        ("simple return", "r_t = P_t / P_(t-1) - 1", "Percentage price change over one interval.", "Use for account and portfolio arithmetic."),
        ("log return", "g_t = ln(P_t / P_(t-1))", "Continuously compounded return.", "Useful because log returns add through time."),
        ("variance", "Var(X) = E[(X - E[X])^2]", "Squared dispersion around the mean.", "Inspect together with tails and time dependence."),
        ("volatility", "sigma = sqrt(Var(r))", "Standard deviation of returns for a stated interval.", "Always state sampling frequency, window, and annualization."),
        ("correlation", "rho_xy = Cov(X,Y)/(sigma_x sigma_y)", "Standardized linear co-movement.", "Estimate on aligned returns and examine stability."),
        ("z-score", "z = (x - mean) / standard_deviation", "Standardized distance from an estimated baseline.", "Fit the baseline only with historically available data."),
        ("maximum drawdown", "DD_t = W_t/max(W_0...W_t) - 1", "Largest peak-to-trough loss in a wealth path.", "Pair depth with duration and recovery time."),
        ("Sharpe ratio", "mean(excess return)/std(excess return)", "Risk-adjusted average return under strong assumptions.", "Report frequency, annualization, costs, and uncertainty."),
        ("expected shortfall", "E[Loss | Loss exceeds VaR]", "Average loss beyond a selected loss quantile.", "Stress the estimation window and tail model."),
        ("portfolio variance", "sigma_p^2 = w' Sigma w", "Variance implied by weights and covariance.", "Use stable estimates and explicit constraints."),
    ]
]
