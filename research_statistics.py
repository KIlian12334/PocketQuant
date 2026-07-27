"""Neutral statistical summaries for event studies."""

from __future__ import annotations

import numpy as np
import pandas as pd


def summarize_observations(frame: pd.DataFrame, *, seed: int = 731) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    rows = []
    rng = np.random.default_rng(seed)
    for outcome, group in frame.groupby("outcome", sort=False):
        values = pd.to_numeric(group["value"], errors="coerce").dropna().to_numpy(dtype=float)
        censored = int(group.get("censored", pd.Series(False, index=group.index)).fillna(False).sum())
        row = {
            "outcome": outcome,
            "function": str(group["function"].iloc[0]) if "function" in group else "",
            "events": int(group["position"].nunique()),
            "observations": int(len(values)),
            "censored": censored,
            "mean": np.nan,
            "median": np.nan,
            "std": np.nan,
            "q05": np.nan,
            "q25": np.nan,
            "q75": np.nan,
            "q95": np.nan,
            "positive_rate": np.nan,
            "mean_ci_low": np.nan,
            "mean_ci_high": np.nan,
            "completion_rate": np.nan,
            "km_median": np.nan,
            "restricted_mean": np.nan,
        }
        if len(values):
            row.update(
                mean=float(np.mean(values)),
                median=float(np.median(values)),
                std=float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                q05=float(np.quantile(values, 0.05)),
                q25=float(np.quantile(values, 0.25)),
                q75=float(np.quantile(values, 0.75)),
                q95=float(np.quantile(values, 0.95)),
                positive_rate=float(np.mean(values > 0)),
            )
            if len(values) > 1:
                samples = rng.choice(values, size=(1000, len(values)), replace=True).mean(axis=1)
                row["mean_ci_low"], row["mean_ci_high"] = [
                    float(value) for value in np.quantile(samples, [0.025, 0.975])
                ]
            else:
                row["mean_ci_low"] = row["mean_ci_high"] = float(values[0])
        if str(row["function"]).startswith("time_to_") and len(group):
            row["completion_rate"] = float(1.0 - censored / len(group))
            survival = kaplan_meier_table(group)
            if not survival.empty:
                median_rows = survival[
                    survival["survival_probability"] <= 0.5
                ]
                if not median_rows.empty:
                    row["km_median"] = float(median_rows.iloc[0]["bars"])
                previous_time = 0.0
                previous_survival = 1.0
                restricted_mean = 0.0
                for _, survival_row in survival.iterrows():
                    current_time = float(survival_row["bars"])
                    restricted_mean += (
                        previous_survival * (current_time - previous_time)
                    )
                    previous_time = current_time
                    previous_survival = float(
                        survival_row["survival_probability"]
                    )
                row["restricted_mean"] = float(restricted_mean)
        rows.append(row)
    return pd.DataFrame(rows)


def compare_with_baseline(event_summary: pd.DataFrame, baseline_summary: pd.DataFrame) -> pd.DataFrame:
    if event_summary.empty:
        return event_summary
    if baseline_summary.empty:
        result = event_summary.copy()
        result["baseline_mean"] = np.nan
        result["mean_difference"] = np.nan
        return result
    baseline = baseline_summary[["outcome", "mean", "median"]].rename(
        columns={"mean": "baseline_mean", "median": "baseline_median"}
    )
    result = event_summary.merge(baseline, on="outcome", how="left")
    result["mean_difference"] = result["mean"] - result["baseline_mean"]
    result["median_difference"] = result["median"] - result["baseline_median"]
    return result


def kaplan_meier_table(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "censored" not in frame:
        return pd.DataFrame()
    data = frame[["value", "censored"]].copy()
    data["value"] = pd.to_numeric(data["value"], errors="coerce")
    data = data.dropna().sort_values("value")
    if data.empty or not data["censored"].any():
        return pd.DataFrame()
    at_risk = len(data)
    survival = 1.0
    rows = []
    for time_value, group in data.groupby("value", sort=True):
        events = int((~group["censored"].astype(bool)).sum())
        censored = int(group["censored"].astype(bool).sum())
        if at_risk and events:
            survival *= 1.0 - events / at_risk
        rows.append(
            {
                "bars": float(time_value),
                "at_risk": int(at_risk),
                "events": events,
                "censored": censored,
                "survival_probability": float(survival),
            }
        )
        at_risk -= events + censored
    return pd.DataFrame(rows)
