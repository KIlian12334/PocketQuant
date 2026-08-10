"""Prompt extension for PocketQuant's optional Advanced Features mode."""

from price_action_features import feature_catalog_text


FEATURE_LANGUAGE_GUIDE = """

ADVANCED FEATURES

When this extension is appended, `features` is an additional supported top-level
key even if the base prompt lists a smaller standard-mode key set.
You may optionally add a top-level `features` JSON object. Each key is a new
dataframe column using the normal interval_asset_column naming order. Each value
is a function-expression string:

"features": {
  "15m_BTC-USD_atr_custom":
    "atr(high=(15m_BTC-USD_high); low=(15m_BTC-USD_low); close=(15m_BTC-USD_close); lookback=14)",
  "15m_BTC-USD_pivot_high":
    "pivot_price(source=(15m_BTC-USD_high); direction=high; left_bars=5; right_bars=3; normalizer=(15m_BTC-USD_atr_custom); min_prominence=1)",
  "15m_BTC-USD_higher_highs":
    "trend_points(points=(15m_BTC-USD_pivot_high); direction=up; min_points=3; min_trend_duration=20; max_trend_duration=150; normalizer=(15m_BTC-USD_atr_custom); min_total_movement=5)",
  "15m_BTC-USD_top_trendline":
    "fit_trendline(points=(15m_BTC-USD_higher_highs); method=robust_regression; min_points=3; max_points=8; max_age=150; output=price)",
  "15m_BTC-USD_distance_atr":
    "normalized_distance(source=(15m_BTC-USD_close); reference=(15m_BTC-USD_top_trendline); normalizer=(15m_BTC-USD_atr_custom))"
}

Rules:
- Separate named arguments with semicolons.
- Inputs in parentheses reference OHLCV, ordinary indicators, or earlier features.
- Dependencies are calculated automatically in A/B/C/D order.
- A feature must never reference itself or create a dependency cycle.
- Feature keys must not overwrite downloaded OHLCV or ordinary indicator columns.
- Use numerical outputs wherever possible. Comparisons and action clauses turn
  those numbers into signals exactly as in the standard DSL.
- Sparse structures and unavailable fitted levels are NaN, not zero.
- Use `output=...` to request price, slope, fit_score, age, state, boundaries,
  counts, or other documented outputs from multi-result calculations.
- Pivots are causal: `right_bars` is a real confirmation delay.
- `event_pulse` emits sparse 1.0 values only on event candles; NaN means no event.
- Use `event_count` with either `start_event` plus `end_event`, or one
  `boundary_event` with `boundary_mode=consecutive`. Do not mix both forms.
- LiteScript also accepts `boundary_event=start_event + end_event` as a compact
  spelling for distinct boundaries. The translator maps the left pulse to the
  start and the right pulse to the end; it is not numerical addition. Prefer
  explicit `start_event` and `end_event` when their roles are already known.
- `event_count(output=completed)` is sparse and appears only on a valid end
  boundary. `held` retains the latest completed count; `running` exposes the
  current active count. Expired or restarted incomplete episodes are discarded.
- `event_count` has no event-count ceiling. Do not clamp an observation statistic
  or adaptive quota unless the user explicitly requests a minimum or maximum.
- Ordinary `rolling_mean` is candle-based. For an exact statistic over sparse
  completed episodes, use `observation_statistic`; each finite source value then
  contributes one equally weighted observation regardless of candle spacing.
- Do not add `features` when ordinary indicators and comparisons are sufficient.

Event composition example:
"features": {
  "1h_BTC-USD_uptrend_start":
    "event_pulse(source=(1h_BTC-USD_structure_state); mode=enter_state; value=1)",
  "1h_BTC-USD_uptrend_end":
    "event_pulse(source=(1h_BTC-USD_structure_state); mode=exit_state; value=1)",
  "1h_BTC-USD_higher_low_event":
    "event_pulse(source=(1h_BTC-USD_higher_lows); mode=finite)",
  "1h_BTC-USD_completed_higher_low_count":
    "event_count(event=(1h_BTC-USD_higher_low_event); start_event=(1h_BTC-USD_uptrend_start); end_event=(1h_BTC-USD_uptrend_end); output=completed)"
}

Compact signatures (`output` selects a numerical result where shown):
- formula(expression; compiler-generated for safe row arithmetic using +, -, *, /)
- true_range(high; low; close)
- atr(high; low; close; lookback)
- linear_transform(source; multiplier=1; offset=0; minimum optional; maximum optional)
- observation_statistic(source; statistic=mean|median|min|max|std|percentile; observations; minimum_observations=1; percentile=50; rounding=none|floor|ceil|nearest; minimum/maximum optional; output=value|count|update)
- rolling_min/max/mean/std/mad(source; lookback)
- rolling_volatility(source; lookback)
- rolling_percentile(source; lookback)
- zscore(source; lookback)
- normalized_distance(source; reference; normalizer optional; signed=true)
- change(source; bars; unit=price|percent; normalizer optional)
- slope(source; lookback; unit=price_per_bar|percent_per_bar|atr_per_bar; normalizer optional)
- acceleration(source; lookback; acceleration_bars; unit; normalizer optional)
- path_length(source; lookback; normalizer optional)
- movement_efficiency(source; lookback)
- direction_changes(source; lookback; minimum_change; normalizer optional)
- candle_body(open; close; signed=false)
- candle_range(high; low)
- upper_wick/lower_wick(open; high; low; close)
- body_to_range(open; high; low; close)
- close_location(high; low; close)
- candle_overlap(high; low; output=percentage|price)
- gap_size(high; low; direction=up|down)
- pivot_price(source; direction=high|low; left_bars; right_bars; min_prominence; normalizer optional; min_separation_bars)
- last_pivot_price(pivots; max_age)
- pivot_age/pivot_spacing(pivots)
- pivot_prominence(pivots; normalizer optional)
- swing_size/swing_duration/swing_direction(pivot_highs; pivot_lows; normalizer optional)
- filter_points/significant_swing_price(points; min_distance; normalizer optional; min_separation_bars)
- select_points(points; selection=most_recent|highest|lowest; count; max_age; output=price|age)
- trend_points(points; direction=up|down; min_points; min_trend_duration; max_trend_duration; min_total_movement; normalizer optional). When passed directly to fit_trendline, all points in the causally confirmed current sequence are fitted, so matching min_points=N means N points rather than two compounded N thresholds; a structural reset clears the fitter's prior sequence.
- fit_trendline(points; method=last_two_points|linear_regression|robust_regression|quantile_regression; quantile optional; min_points; max_points; max_age; min_fit_score; output=price|slope|slope_pct|total_change_pct|fit_score|point_count|age|state)
- fit_curve(source; lookback; degree; output=value|first_derivative|second_derivative|fit_score)
- piecewise_trend(source; lookback; min_segment_bars; change_window)
- fit_trend_channel(source; lookback; width_method=std|atr; normalizer required for atr; width_value; output=upper|center|lower|width|slope|fit_score|state)
- channel_position(source; upper; lower)
- channel_width(upper; lower; normalizer optional)
- trendline_touch_count(source; trendline; tolerance; normalizer optional; min_separation_bars; lookback)
- trendline_error/break_distance(source; reference; normalizer optional)
- trendline_strength(fit_score; touch_count; average_error optional; violation_count optional)
- cluster_points/price_cluster_level/price_cluster_boundary/support_zone/resistance_zone(points; tolerance; normalizer optional; min_points; max_age; selection=strongest|recent; output=price|upper|lower|touch_count|age)
- level_touch_count(source; level; tolerance; normalizer optional; min_separation_bars; lookback)
- level_violation_count(source; level; direction=above|below; tolerance; normalizer optional; lookback)
- level_rejection_size(source; level; observation_bars; tolerance; normalizer optional)
- level_age(level)
- bars_beyond_level(source; reference; direction=above|below)
- bars_since_cross(source; reference; direction=above|below; max_age)
- event_pulse(source; mode=finite|positive|equals|rising_edge|enter_state|exit_state|cross_above|cross_below|becomes_finite|change; value defaults to 1, or 0 for positive; reference required for crosses)
- event_count(event; start_event+end_event OR boundary_event; event_mode=finite|positive|equals|rising_edge; start/end/boundary modes and values optional; maximum_duration optional; include_start=false; include_end=false; restart_on_new_start=true; reopen_on_boundary=true; output=completed|held|running|active|duration)
- event_window_extreme(source; start_event; end_event; operation=min|max; maximum_duration; event_value=1)
- event_projection(value; slope; event; event_value=0; maximum_duration)
- maximum_excursion/maximum_break_distance(source; reference; direction=above|below; lookback; normalizer optional)
- three_bar_gap_size(high; low; direction=bullish|bearish; offset=2; normalizer optional)
- last_gap_upper/last_gap_lower/gap_age(high; low; direction; offset; maximum_age)
- gap_fill_percentage(source; upper; lower; direction)
- active_gap_count(high; low; direction=either|bullish|bearish; offset; maximum_age)
- range_upper/range_lower(high; low; source optional; lookback; max_width; max_slope; normalizer optional)
- range_width(upper; lower; normalizer optional)
- range_position(source; upper; lower)
- range_duration(upper; lower)
- compression_score(volatility; lookback)
- structure_state(pivot_highs; pivot_lows): 0 unresolved, 1 HH+HL, 2 LH+LL, 3 expanding, 4 contracting
- structure_run_length(structure_state; target_state)
- last_structural_high(pivot_highs; max_age)
- last_structural_low(pivot_lows; max_age)
- recovery_fraction(source; excursion_reference; recovery_reference)
- select_active_level/select_active_zone/select_active_trendline(source; level1; level2...; selection=closest|highest|lowest)

Registered feature functions:
""" + feature_catalog_text()

FEATURE_SYSTEM_PROMPT = FEATURE_LANGUAGE_GUIDE + """

Return one complete strategy JSON object and no prose.
"""


def advanced_system_prompt(base_prompt: str) -> str:
    return f"{base_prompt.rstrip()}\n{FEATURE_SYSTEM_PROMPT}"
