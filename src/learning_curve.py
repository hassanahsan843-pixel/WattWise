"""
learning_curve.py - Does more training data help? Train both models on 10, 20, 35 and 50
households and always test on all 50 households (same test periods as the main evaluation).

If the scores flatten out, the models already have enough data.
Run with: python -m src.learning_curve   (writes reports/learning_curve.csv)
"""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, mean_absolute_error, precision_score, recall_score

from src.anomaly import inject_anomalies, score, train_isolation_forest
from src.features import build_features
from src.forecast import make_forecast_features, predict, train_rf

SIZES = [10, 20, 35, 50]


def main(path: str = "data/processed/hourly.parquet") -> pd.DataFrame:
    df = pd.read_parquet(path).dropna(subset=["kwh"]).sort_values("timestamp").reset_index(drop=True)
    households = sorted(df["household_id"].unique())
    rng = np.random.default_rng(0)
    order = list(rng.permutation(households))

    # Anomaly test set: identical to evaluate_anomaly_detection (75/25 split, seed 42)
    split = df["timestamp"].iloc[int(len(df) * 0.75)]
    train_a, test_a = df[df.timestamp < split], df[df.timestamp >= split]
    injected = inject_anomalies(test_a, seed=42, anomaly_rate=0.03)
    combined = build_features(pd.concat([train_a.assign(true_anomaly=0, anomaly_type="normal"), injected],
                                        ignore_index=True))
    test_features = combined[combined.timestamp >= split]
    train_features_all = build_features(train_a)

    # Forecast test set: identical to evaluate_forecasting (last 30 days)
    cutoff = df["timestamp"].max().normalize() - pd.Timedelta(days=29)
    train_f, test_f = df[df.timestamp < cutoff], df[df.timestamp >= cutoff]
    grid = pd.date_range(cutoff, periods=720, freq="1h")
    actual = np.stack([test_f[test_f.household_id == h].set_index("timestamp")["kwh"].reindex(grid).to_numpy()
                       for h in households])
    seen = ~np.isnan(actual)
    forecast_rows_all = make_forecast_features(train_f)

    rows = []
    for k in SIZES:
        subset = order[:k]
        t0 = time.time()
        if_train = train_features_all[train_features_all.household_id.isin(subset)]
        model = train_isolation_forest(if_train, contamination=0.01, save_path=None)
        scored = score(model, test_features)
        y, p = scored["true_anomaly"], scored["anomaly_flag"].astype(int)
        if_secs = time.time() - t0

        t0 = time.time()
        rf_train = forecast_rows_all[forecast_rows_all.household_id.isin(subset)]
        rf = train_rf(rf_train, save_path=None)
        preds = np.stack([predict(rf, train_f[train_f.household_id == h], 30)["predicted_kwh"].to_numpy()
                          for h in households])
        rf_secs = time.time() - t0

        rows.append({
            "households_for_training": k,
            "anomaly_training_hours": len(if_train),
            "anomaly_precision": round(precision_score(y, p), 4),
            "anomaly_recall": round(recall_score(y, p), 4),
            "anomaly_f1": round(f1_score(y, p), 4),
            "forecast_training_rows": len(rf_train),
            "forecast_mae_kwh": round(mean_absolute_error(actual[seen], preds[seen]), 4),
            "train_seconds_if": round(if_secs, 1),
            "train_seconds_rf": round(rf_secs, 1),
        })
        print(rows[-1], flush=True)

    result = pd.DataFrame(rows)
    result.to_csv("reports/learning_curve.csv", index=False)
    return result


if __name__ == "__main__":
    print(main().to_string(index=False))
