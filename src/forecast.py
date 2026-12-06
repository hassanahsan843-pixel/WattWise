"""
forecast.py - Direct multi-step electricity forecasting with a Random Forest.

For a forecast starting at an "origin" hour, every future hour is predicted from
information known BEFORE the origin (the same weekly slot in the last 4 weeks,
the same hour of day in the last 28 days, recent average level) plus the calendar
and a seasonal temperature estimate. Predictions are never fed back as inputs,
so errors do not accumulate over the 30 days.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import matplotlib
matplotlib.use("Agg")  # file output only, no GUI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.preprocess import merge_context

MAX_HORIZON = 720     # 30 days
MIN_HISTORY = 168     # one week is the least that gives a weekly slot
WINDOW = 672          # 28 days of history are used


def get_forecast_feature_cols() -> List[str]:
    """Feature columns consumed by the Random Forest forecaster."""
    return [
        "slot_week_1", "slot_week_2", "slot_week_3", "slot_week_4",
        "slot_median", "slot_mean", "hour_median_28d", "hour_mean_28d",
        "level_7d", "level_28d",
        "hour", "dayofweek", "is_holiday", "temperature", "days_ahead",
    ]


def _hourly_series(df: pd.DataFrame) -> pd.Series:
    """One household's kWh on a continuous hourly index (missing hours are NaN)."""
    series = df.assign(timestamp=pd.to_datetime(df["timestamp"])).set_index("timestamp")["kwh"]
    return series[~series.index.duplicated()].sort_index().asfreq("1h").astype(float)


def _calendar(times: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar inputs. Temperature is the seasonal estimate, as future weather is unknown."""
    context = merge_context(pd.DataFrame({"timestamp": times}))
    return pd.DataFrame({
        "hour": times.hour,
        "dayofweek": times.day_of_week,
        "is_holiday": context["is_holiday"].to_numpy(),
        "temperature": context["temperature"].to_numpy(),
    })


def _origin_features(history: np.ndarray, calendar: pd.DataFrame) -> pd.DataFrame:
    """Features for len(calendar) hours that follow `history` (values before the origin)."""
    horizon = len(calendar)
    past = np.full(WINDOW, np.nan)
    recent = history[-WINDOW:]
    past[WINDOW - len(recent):] = recent

    level_28 = np.nanmean(past) if np.isfinite(past).any() else 0.0
    level_7 = np.nanmean(past[-168:]) if np.isfinite(past[-168:]).any() else level_28

    steps = np.arange(horizon)
    weeks = past.reshape(4, 168)[::-1]                    # row 0 = most recent week
    slots = pd.DataFrame(weeks[:, steps % 168].T)         # horizon x 4
    days = pd.DataFrame(past.reshape(28, 24).T)           # 24 x 28
    by_hour = steps % 24

    out = pd.DataFrame({f"slot_week_{k + 1}": slots[k] for k in range(4)})
    out["slot_median"] = slots.median(axis=1)
    out["slot_mean"] = slots.mean(axis=1)
    out["hour_median_28d"] = days.median(axis=1).to_numpy()[by_hour]
    out["hour_mean_28d"] = days.mean(axis=1).to_numpy()[by_hour]
    out = out.fillna(level_28)
    out["level_7d"] = level_7
    out["level_28d"] = level_28
    for col in calendar.columns:
        out[col] = calendar[col].to_numpy()
    out["days_ahead"] = steps / 24.0
    return out[get_forecast_feature_cols()].astype(np.float32)


def make_forecast_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build training rows: for each household take a forecast origin every week and
    create one row per future hour (up to 30 days) with the actual kWh as target.
    Only data inside `df` is used, so pass the training period only.
    """
    if "household_id" not in df.columns:
        df = df.assign(household_id="SINGLE")

    frames = []
    for household, group in df.groupby("household_id"):
        series = _hourly_series(group)
        calendar = _calendar(series.index)
        values = series.to_numpy()
        for origin in range(MIN_HISTORY, len(values), 168):
            end = min(origin + MAX_HORIZON, len(values))
            rows = _origin_features(values[:origin], calendar.iloc[origin:end])
            rows["kwh"] = values[origin:end]
            rows["timestamp"] = series.index[origin:end]
            rows["household_id"] = household
            frames.append(rows)
    if not frames:
        raise ValueError("Need more than 7 days of readings to build forecast training rows.")
    return pd.concat(frames, ignore_index=True).dropna(subset=["kwh"])


def train_rf(
    train_df: pd.DataFrame,
    save_path: Optional[Union[str, Path]] = "models/rf_forecast.joblib",
    n_estimators: int = 60,
    random_state: int = 42,
) -> RandomForestRegressor:
    """Fit the Random Forest on rows produced by make_forecast_features."""
    large = len(train_df) > 200_000
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=16,
        # Chosen on a November 2013 validation month (src/tune_forecast.py)
        min_samples_leaf=50 if large else 5,
        max_samples=0.1 if large else None,
        max_features=0.8,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(train_df[get_forecast_feature_cols()].to_numpy(), train_df["kwh"].to_numpy())

    if save_path:
        out_p = Path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, out_p, compress=3)
    return model


def predict(
    model: RandomForestRegressor,
    history: pd.DataFrame,
    horizon_days: int = 30,
) -> pd.DataFrame:
    """
    Forecast the hours after the end of one household's history (up to 30 days).
    The 10th and 90th percentiles of the individual tree predictions give the spread.
    """
    hours = horizon_days * 24
    if hours > MAX_HORIZON:
        raise ValueError("The forecaster supports at most 30 days.")
    series = _hourly_series(history)
    times = pd.date_range(series.index[-1] + pd.Timedelta(hours=1), periods=hours, freq="1h")
    x = _origin_features(series.to_numpy(), _calendar(times)).to_numpy()

    trees = np.stack([tree.predict(x) for tree in model.estimators_])
    mean = np.maximum(trees.mean(axis=0), 0.0)
    lower = np.clip(np.percentile(trees, 10, axis=0), 0.0, mean)
    upper = np.maximum(np.percentile(trees, 90, axis=0), mean)
    return pd.DataFrame({
        "timestamp": times,
        "predicted_kwh": mean.round(4),
        "lower_bound": lower.round(4),
        "upper_bound": upper.round(4),
    })


def naive_baseline_forecast(history: pd.DataFrame, horizon_hours: int, weeks: int = 1) -> np.ndarray:
    """Repeat last week (weeks=1), or the per-slot median of the last `weeks` weeks."""
    values = _hourly_series(history).to_numpy()[-168 * weeks:]
    pattern = pd.DataFrame(values.reshape(weeks, 168)).median(axis=0)
    return np.resize(pattern.fillna(np.nanmean(values)).to_numpy(), horizon_hours)


def evaluate_forecasting(
    hourly_df: pd.DataFrame,
    test_days: int = 30,
    reports_dir: Union[str, Path] = "reports",
    tariff_per_kwh: float = 0.28,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Train on everything before the last `test_days`, forecast that whole period for
    every household, and compare with two simple baselines.

    Reports hourly MAE, RMSE, WAPE (MAPE is meaningless when readings are near zero)
    and the mean absolute error of the period's energy cost per household.
    """
    rep_path = Path(reports_dir)
    (rep_path / "figures").mkdir(parents=True, exist_ok=True)

    data = hourly_df.dropna(subset=["kwh"])
    cutoff = data["timestamp"].max().normalize() - pd.Timedelta(days=test_days - 1)
    train_raw = data[data["timestamp"] < cutoff]
    test_raw = data[data["timestamp"] >= cutoff]

    # Evaluation model only: never overwrite the production model on disk
    model = train_rf(make_forecast_features(train_raw), save_path=None)

    hours = test_days * 24
    grid = pd.date_range(cutoff, periods=hours, freq="1h")
    ids = sorted(test_raw["household_id"].unique())
    rf, naive, median4, actual_rows = [], [], [], []
    for household in ids:
        history = train_raw[train_raw["household_id"] == household]
        truth = test_raw[test_raw["household_id"] == household].set_index("timestamp")["kwh"]
        actual_rows.append(truth.reindex(grid).to_numpy())
        forecast = predict(model, history, test_days).set_index("timestamp")["predicted_kwh"]
        rf.append(forecast.reindex(grid).to_numpy())
        naive.append(naive_baseline_forecast(history, hours))
        median4.append(naive_baseline_forecast(history, hours, weeks=4))

    actual = np.stack(actual_rows)
    seen = ~np.isnan(actual)  # missing test hours are not scored
    preds = {
        "Random Forest Forecaster": np.stack(rf),
        "Naive Baseline (Repeat Last Week)": np.stack(naive),
        "4-Week Median Baseline": np.stack(median4),
    }

    rows = []
    for name, p in preds.items():
        truth, guess = actual[seen], p[seen]
        cost_err = np.abs(np.where(seen, p - actual, 0.0).sum(axis=1)) * tariff_per_kwh
        rows.append({
            "Model": name,
            "MAE (kWh)": round(float(mean_absolute_error(truth, guess)), 4),
            "RMSE (kWh)": round(float(np.sqrt(mean_squared_error(truth, guess))), 4),
            "WAPE (%)": round(float(np.abs(guess - truth).sum() / truth.sum()) * 100, 2),
            "Mean Energy Cost Error (GBP)": round(float(cost_err.mean()), 2),
        })
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(rep_path / "forecast_metrics.csv", index=False)

    plt.figure(figsize=(14, 5))
    week = grid[:168]
    plt.plot(week, actual[0][:168], label="Actual", color="#2ca02c", lw=1.8)
    plt.plot(week, preds["Random Forest Forecaster"][0][:168], label="Random Forest",
             color="#1f77b4", ls="--")
    plt.plot(week, preds["Naive Baseline (Repeat Last Week)"][0][:168], label="Repeat last week",
             color="#7f7f7f", ls=":")
    plt.title(f"Forecast vs actual, first test week (household {ids[0]})")
    plt.xlabel("Timestamp")
    plt.ylabel("kWh per hour")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(rep_path / "figures" / "forecast_actual_vs_predicted.png", dpi=200)
    plt.close()

    return metrics_df, {"train_size": len(train_raw), "test_size": len(test_raw),
                        "households_evaluated": len(ids)}
