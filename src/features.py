"""
features.py - Feature engineering for WattWise AI electricity consumption models.

Constructs temporal, meteorological, autoregressive (lag), rolling statistical,
and household-normalized baseline features required by both Isolation Forest
(anomaly detection) and Random Forest (forecasting).
"""

from typing import List, Tuple
import pandas as pd
import numpy as np


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construct rich feature representations from hourly electricity consumption data.

    Features generated per household:
      - hour: Integer [0-23], captures diurnal consumption patterns.
      - dayofweek: Integer [0-6], captures weekly rhythm (Mon=0, Sun=6).
      - is_weekend: Binary flag (1 for Saturday/Sunday, 0 for weekdays).
      - is_holiday: Binary flag (1 for UK bank holidays, 0 otherwise).
      - temperature: Ambient Celsius temperature (strong driver of heating/cooling).
      - rolling_24h_mean: Mean kWh over past 24 hours (smooths daily baseline).
      - rolling_24h_std: Volatility over past 24 hours (distinguishes steady vs noisy loads).
      - rolling_7d_mean: Weekly average consumption level (identifies macro trends).
      - rolling_7d_std: Weekly consumption variance.
      - lag_24h: Energy consumption exactly 24 hours prior (daily seasonality).
      - lag_168h: Energy consumption exactly 168 hours (7 days) prior (weekly seasonality).
      - ratio_to_household_profile: Actual consumption divided by the household's median
        consumption for that exact hour-of-day and day-of-week. A ratio >> 1 indicates abnormal spike;
        a ratio << 1 indicates abnormal drop.

    Args:
        df: Enriched hourly DataFrame containing ['household_id', 'timestamp', 'kwh', 'temperature', 'is_holiday'].

    Returns:
        DataFrame enriched with all engineered features, sorted by household and timestamp.
    """
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["household_id", "timestamp"]).reset_index(drop=True)

    # 1. Calendar / Temporal features
    df["hour"] = df["timestamp"].dt.hour
    df["dayofweek"] = df["timestamp"].dt.day_of_week
    df["month"] = df["timestamp"].dt.month
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

    if "is_holiday" not in df.columns:
        df["is_holiday"] = 0

    if "temperature" not in df.columns:
        df["temperature"] = 12.0

    featured_groups: List[pd.DataFrame] = []

    for _, group in df.groupby("household_id", as_index=False):
        grp = group.copy().sort_values("timestamp")
        grp = grp.set_index("timestamp")

        # Autoregressive lag features (24 hours and 7 days = 168 hours)
        # Using shift(1) at 24h/168h intervals ensures strictly causal (historical) inputs
        grp["lag_24h"] = grp["kwh"].shift(24)
        grp["lag_168h"] = grp["kwh"].shift(168)

        # Rolling statistics over past 24 hours (closed='left' to prevent data leakage)
        # Shift by 1 period so current hour is not included in historical rolling metrics
        shifted_kwh = grp["kwh"].shift(1)
        grp["rolling_24h_mean"] = shifted_kwh.rolling(window=24, min_periods=6).mean()
        grp["rolling_24h_std"] = shifted_kwh.rolling(window=24, min_periods=6).std().fillna(0.0)

        # Rolling statistics over past 7 days (168 hours)
        grp["rolling_7d_mean"] = shifted_kwh.rolling(window=168, min_periods=24).mean()
        grp["rolling_7d_std"] = shifted_kwh.rolling(window=168, min_periods=24).std().fillna(0.0)

        grp = grp.reset_index()
        grp["history_hours"] = np.arange(len(grp))  # past readings available to this row

        # Household profile = median of PAST readings in the same (weekday, hour) slot.
        # shift(1) keeps the current and all future readings out, so there is no leakage.
        def past_median(series: pd.Series) -> pd.Series:
            return series.shift(1).expanding().median()

        slot_median = grp.groupby(["dayofweek", "hour"])["kwh"].transform(past_median)
        hour_median = grp.groupby("hour")["kwh"].transform(past_median)
        grp["profile_median"] = (
            slot_median.fillna(hour_median).fillna(past_median(grp["kwh"])).fillna(grp["kwh"])
        )

        # Ratio to normal profile (floor avoids division by zero)
        safe_median = grp["profile_median"].clip(lower=0.02)
        grp["ratio_to_household_profile"] = np.round(grp["kwh"] / safe_median, 4).clip(lower=0.0001)

        # Short history falls back to past-only values (never backfill from the future)
        grp["lag_24h"] = grp["lag_24h"].fillna(grp["profile_median"])
        grp["lag_168h"] = grp["lag_168h"].fillna(grp["profile_median"])
        grp["rolling_24h_mean"] = grp["rolling_24h_mean"].fillna(grp["profile_median"])
        grp["rolling_24h_std"] = grp["rolling_24h_std"].fillna(0.05)
        grp["rolling_7d_mean"] = grp["rolling_7d_mean"].fillna(grp["rolling_24h_mean"])
        grp["rolling_7d_std"] = grp["rolling_7d_std"].fillna(grp["rolling_24h_std"])

        # Relative normalized deviation features (scale-invariant across households)
        safe_std = grp["rolling_24h_std"].clip(lower=0.02)
        grp["zscore_rolling_24h"] = np.round((grp["kwh"] - grp["rolling_24h_mean"]) / safe_std, 4)
        grp["diff_lag_24h"] = np.round((grp["kwh"] - grp["lag_24h"]) / safe_std, 4)
        grp["diff_lag_168h"] = np.round((grp["kwh"] - grp["lag_168h"]) / safe_std, 4)

        # Log ratios treat "3x higher" and "3x lower" symmetrically, so drops are as visible
        # as spikes; the +0.02 kWh offset keeps near-zero readings stable
        grp["log_ratio_to_profile"] = np.round(
            np.log((grp["kwh"] + 0.02) / (grp["profile_median"] + 0.02)), 4)
        grp["log_ratio_to_24h_mean"] = np.round(
            np.log((grp["kwh"] + 0.02) / (grp["rolling_24h_mean"] + 0.02)), 4)
        # Absolute excess over the usual level, in kWh (separates big loads from tiny wobbles)
        grp["diff_from_profile_kwh"] = np.round(grp["kwh"] - grp["profile_median"], 4)

        featured_groups.append(grp)

    featured_df = pd.concat(featured_groups, ignore_index=True)
    return featured_df


# Rows with less past data than this are not flagged: there is no baseline to compare with
WARMUP_HOURS = 168


def get_feature_columns() -> List[str]:
    """Features fed into the Isolation Forest anomaly detector.
    Uses scale-invariant household-relative deviation features so the model
    detects true behavioral anomalies rather than raw household baseline differences.
    Chosen on the July-September validation period (src/tune_anomaly.py).
    """
    return [
        "log_ratio_to_profile",
        "diff_from_profile_kwh",
        "log_ratio_to_24h_mean",
        "diff_lag_24h",
        "diff_lag_168h",
        "hour",
    ]


def get_all_feature_columns() -> List[str]:
    """Complete list of all engineered temporal and load features."""
    return [
        "hour",
        "dayofweek",
        "is_weekend",
        "is_holiday",
        "temperature",
        "rolling_24h_mean",
        "rolling_24h_std",
        "rolling_7d_mean",
        "rolling_7d_std",
        "lag_24h",
        "lag_168h",
        "ratio_to_household_profile",
        "zscore_rolling_24h",
        "diff_lag_24h",
        "diff_lag_168h",
        "log_ratio_to_profile",
        "log_ratio_to_24h_mean",
        "diff_from_profile_kwh",
    ]
