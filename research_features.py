"""Causal, research-only feature extensions for PocketQuant.

The strategy engine is deliberately not modified.  This module builds a separate
registry by copying the established feature registry and adding measurements that
are especially useful for cross-asset and statistical research.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from price_action_features import (
    FEATURE_REGISTRY,
    FeatureFunction,
    _integer,
    _number,
    _series,
    _text,
    order_feature_specs,
    parse_features,
)


def _returns(source: pd.Series, periods: int, method: str) -> pd.Series:
    if method == "log":
        return np.log(source.replace(0, np.nan)).diff(periods)
    if method not in {"simple", "percent"}:
        raise ValueError("method must be `simple` or `log`.")
    return source.pct_change(periods, fill_method=None)


def _availability_column(series: pd.Series) -> str | None:
    name = str(series.name or "")
    match = __import__("re").match(
        r"^(1m|5m|15m|30m|1h|4h|1d|1w|1mo)_(.+)_(open|high|low|close|volume)$",
        name,
    )
    return f"{match.group(1)}_{match.group(2)}__bar_available" if match else None


def _actual_observations(df: pd.DataFrame, series: pd.Series) -> pd.Series:
    availability = _availability_column(series)
    if availability and availability in df.columns:
        return series.where(df[availability].fillna(False).astype(bool))
    return series


def _rolling_pair(
    left: pd.Series,
    right: pd.Series,
    lookback: int,
    operation,
) -> pd.Series:
    left_values = left.to_numpy(dtype=float)
    right_values = right.to_numpy(dtype=float)
    output = np.full(len(left), np.nan)
    paired_left: list[float] = []
    paired_right: list[float] = []
    for index, (left_value, right_value) in enumerate(zip(left_values, right_values)):
        if np.isfinite(left_value) and np.isfinite(right_value):
            paired_left.append(float(left_value))
            paired_right.append(float(right_value))
            if len(paired_left) >= lookback:
                output[index] = operation(
                    np.asarray(paired_left[-lookback:]),
                    np.asarray(paired_right[-lookback:]),
                )
    return pd.Series(output, index=left.index).ffill()


def feature_return(df: pd.DataFrame, args: dict[str, Any]) -> pd.Series:
    source = _actual_observations(df, _series(df, args, "source"))
    return _returns(
        source,
        _integer(args, "periods", 1),
        _text(args, "method", "simple"),
    )


def feature_log_return(df: pd.DataFrame, args: dict[str, Any]) -> pd.Series:
    updated = dict(args)
    updated.setdefault("method", "log")
    return feature_return(df, updated)


def feature_rolling_correlation(df: pd.DataFrame, args: dict[str, Any]) -> pd.Series:
    left = _series(df, args, "source_a")
    right = _series(df, args, "source_b")
    lookback = _integer(args, "lookback", 60, minimum=3)
    method = _text(args, "method", "pearson")
    if method == "spearman":
        return _rolling_pair(
            left,
            right,
            lookback,
            lambda x, y: np.corrcoef(
                pd.Series(x).rank().to_numpy(),
                pd.Series(y).rank().to_numpy(),
            )[0, 1],
        )
    if method != "pearson":
        raise ValueError("method must be `pearson` or `spearman`.")
    return _rolling_pair(left, right, lookback, lambda x, y: np.corrcoef(x, y)[0, 1])


def feature_rolling_covariance(df: pd.DataFrame, args: dict[str, Any]) -> pd.Series:
    return _rolling_pair(
        _series(df, args, "source_a"),
        _series(df, args, "source_b"),
        _integer(args, "lookback", 60, minimum=3),
        lambda x, y: np.cov(x, y, ddof=1)[0, 1],
    )


def feature_rolling_beta(df: pd.DataFrame, args: dict[str, Any]) -> pd.Series:
    target = _series(df, args, "target")
    benchmark = _series(df, args, "benchmark")
    lookback = _integer(args, "lookback", 60, minimum=3)
    return _rolling_pair(
        target,
        benchmark,
        lookback,
        lambda x, y: np.cov(x, y, ddof=1)[0, 1] / np.var(y, ddof=1)
        if np.var(y, ddof=1) != 0
        else np.nan,
    )


def feature_rolling_regression(df: pd.DataFrame, args: dict[str, Any]) -> pd.Series:
    target = _series(df, args, "target")
    predictor = _series(df, args, "predictor")
    lookback = _integer(args, "lookback", 60, minimum=3)
    output = _text(args, "output", "residual")
    def calculate(x, y):
        beta = np.cov(x, y, ddof=1)[0, 1] / np.var(y, ddof=1) if np.var(y, ddof=1) else np.nan
        alpha = np.mean(x) - beta * np.mean(y)
        if output == "beta":
            return beta
        if output == "alpha":
            return alpha
        if output == "residual":
            return x[-1] - (alpha + beta * y[-1])
        if output == "r2":
            return np.corrcoef(x, y)[0, 1] ** 2
        return np.nan
    if output in {"beta", "alpha", "residual", "r2"}:
        return _rolling_pair(target, predictor, lookback, calculate)
    raise ValueError("output must be `residual`, `beta`, `alpha`, or `r2`.")


def feature_relative_strength(df: pd.DataFrame, args: dict[str, Any]) -> pd.Series:
    source = _series(df, args, "source")
    benchmark = _series(df, args, "benchmark").replace(0, np.nan)
    ratio = source / benchmark
    lookback = _integer(args, "lookback", 1)
    output = _text(args, "output", "ratio")
    if output == "ratio":
        return ratio
    if output == "change":
        return ratio.pct_change(lookback, fill_method=None)
    if output == "zscore":
        mean = ratio.rolling(lookback).mean()
        return (ratio - mean) / ratio.rolling(lookback).std().replace(0, np.nan)
    raise ValueError("output must be `ratio`, `change`, or `zscore`.")


def feature_spread(df: pd.DataFrame, args: dict[str, Any]) -> pd.Series:
    return (
        _series(df, args, "source_a")
        - _series(df, args, "source_b") * _number(args, "hedge_ratio", 1.0)
        - _number(args, "intercept", 0.0)
    )


def feature_rolling_drawdown(df: pd.DataFrame, args: dict[str, Any]) -> pd.Series:
    source = _series(df, args, "source")
    lookback = _integer(args, "lookback", 252)
    peak = source.rolling(lookback, min_periods=1).max().replace(0, np.nan)
    output = _text(args, "output", "fraction")
    drawdown = source / peak - 1.0
    return drawdown * 100.0 if output == "percent" else drawdown


def feature_drawdown_duration(df: pd.DataFrame, args: dict[str, Any]) -> pd.Series:
    source = _series(df, args, "source")
    lookback = _integer(args, "lookback", 252)
    peak = source.rolling(lookback, min_periods=1).max()
    under_water = (source < peak) & source.notna()
    groups = (~under_water).cumsum()
    return under_water.groupby(groups).cumsum().astype(float)


def feature_rolling_quantile(df: pd.DataFrame, args: dict[str, Any]) -> pd.Series:
    quantile = _number(args, "quantile", 0.5)
    if not 0 <= quantile <= 1:
        raise ValueError("quantile must be between 0 and 1.")
    return _series(df, args, "source").rolling(
        _integer(args, "lookback", 100)
    ).quantile(quantile)


def feature_rolling_rank(df: pd.DataFrame, args: dict[str, Any]) -> pd.Series:
    source = _series(df, args, "source")
    lookback = _integer(args, "lookback", 100)
    return source.rolling(lookback).apply(
        lambda values: float(pd.Series(values).rank(pct=True).iloc[-1]),
        raw=False,
    )


def feature_rolling_skew(df: pd.DataFrame, args: dict[str, Any]) -> pd.Series:
    return _series(df, args, "source").rolling(
        _integer(args, "lookback", 60, minimum=3)
    ).skew()


def feature_rolling_kurtosis(df: pd.DataFrame, args: dict[str, Any]) -> pd.Series:
    return _series(df, args, "source").rolling(
        _integer(args, "lookback", 60, minimum=4)
    ).kurt()


def feature_rolling_autocorrelation(df: pd.DataFrame, args: dict[str, Any]) -> pd.Series:
    source = _series(df, args, "source")
    lookback = _integer(args, "lookback", 60, minimum=3)
    lag = _integer(args, "lag", 1)
    if lag >= lookback:
        raise ValueError("lag must be smaller than lookback.")
    return source.rolling(lookback).apply(
        lambda values: pd.Series(values).autocorr(lag=lag),
        raw=False,
    )


def feature_downside_volatility(df: pd.DataFrame, args: dict[str, Any]) -> pd.Series:
    source = _series(df, args, "source")
    lookback = _integer(args, "lookback", 60, minimum=2)
    threshold = _number(args, "threshold", 0.0)
    downside = source.where(source < threshold, 0.0)
    return downside.rolling(lookback).std()


def feature_rolling_sum(df: pd.DataFrame, args: dict[str, Any]) -> pd.Series:
    return _series(df, args, "source").rolling(
        _integer(args, "lookback", 20)
    ).sum()


def feature_rolling_count(df: pd.DataFrame, args: dict[str, Any]) -> pd.Series:
    source = _series(df, args, "source")
    lookback = _integer(args, "lookback", 20)
    mode = _text(args, "mode", "positive")
    value = _number(args, "value", 0.0)
    if mode == "positive":
        mask = source > value
    elif mode == "negative":
        mask = source < value
    elif mode == "finite":
        mask = source.notna() & np.isfinite(source)
    elif mode == "equals":
        mask = np.isclose(source, value)
    else:
        raise ValueError("mode must be `positive`, `negative`, `finite`, or `equals`.")
    return pd.Series(mask, index=df.index).astype(float).rolling(lookback).sum()


_RESEARCH_ONLY = {
    "return": (feature_return, "Causal simple or log return over prior observations."),
    "log_return": (feature_log_return, "Causal log return over prior observations."),
    "rolling_correlation": (feature_rolling_correlation, "Rolling causal Pearson or Spearman correlation."),
    "rolling_covariance": (feature_rolling_covariance, "Rolling causal covariance."),
    "rolling_beta": (feature_rolling_beta, "Rolling target beta to a benchmark."),
    "rolling_regression": (feature_rolling_regression, "Rolling OLS residual, beta, alpha, or R-squared."),
    "relative_strength": (feature_relative_strength, "Ratio, change, or z-score of one series against another."),
    "spread": (feature_spread, "Linear spread between two series."),
    "rolling_drawdown": (feature_rolling_drawdown, "Current loss from the rolling peak."),
    "drawdown_duration": (feature_drawdown_duration, "Consecutive observations below the rolling peak."),
    "rolling_quantile": (feature_rolling_quantile, "Rolling value at a chosen quantile."),
    "rolling_rank": (feature_rolling_rank, "Current observation's percentile rank in its causal window."),
    "rolling_skew": (feature_rolling_skew, "Rolling sample skewness."),
    "rolling_kurtosis": (feature_rolling_kurtosis, "Rolling sample excess kurtosis."),
    "rolling_autocorrelation": (feature_rolling_autocorrelation, "Rolling autocorrelation at a selected lag."),
    "downside_volatility": (feature_downside_volatility, "Rolling volatility of observations below a threshold."),
    "rolling_sum_research": (feature_rolling_sum, "Rolling sum for research measurements."),
    "rolling_count": (feature_rolling_count, "Rolling count of numerical conditions."),
}


RESEARCH_FEATURE_REGISTRY: dict[str, FeatureFunction] = dict(FEATURE_REGISTRY)
for _name, (_function, _description) in _RESEARCH_ONLY.items():
    RESEARCH_FEATURE_REGISTRY[_name] = FeatureFunction(_function, _description)


def validate_research_features(features: Any) -> None:
    specs = parse_features(features)
    for spec in specs:
        if spec.function not in RESEARCH_FEATURE_REGISTRY:
            available = ", ".join(sorted(RESEARCH_FEATURE_REGISTRY))
            raise ValueError(
                f"Unknown research feature function `{spec.function}` for `{spec.output}`. "
                f"Available functions: {available}"
            )
    order_feature_specs(specs)


def compile_research_features(df: pd.DataFrame, features: Any) -> pd.DataFrame:
    specs = parse_features(features)
    if not specs:
        return df
    result = df.copy()
    collisions = sorted(spec.output for spec in specs if spec.output in result.columns)
    if collisions:
        raise ValueError(f"Research features cannot overwrite columns: {', '.join(collisions)}")
    validate_research_features(features)
    for level in order_feature_specs(specs):
        for spec in level:
            registered = RESEARCH_FEATURE_REGISTRY[spec.function]
            try:
                values = registered.function(result, dict(spec.arguments))
            except Exception as exc:
                raise ValueError(
                    f"Research feature `{spec.output}` failed in `{spec.function}`: {exc}"
                ) from exc
            if not isinstance(values, pd.Series):
                values = pd.Series(values, index=result.index)
            result[spec.output] = pd.to_numeric(values.reindex(result.index), errors="coerce")
    return result


def research_feature_catalog_text() -> str:
    return "\n".join(
        f"- {name}: {registered.description}"
        for name, registered in sorted(RESEARCH_FEATURE_REGISTRY.items())
    )
