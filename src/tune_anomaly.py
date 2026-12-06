"""
tune_anomaly.py - Choose the Isolation Forest features and hyperparameters on a validation period.

Train: Jan-Jun 2013. Validation: Jul-Sep 2013 with injected anomalies (two injection
seeds, results averaged). The final test period (Oct-Dec) is never used here.
Run with: python -m src.tune_anomaly
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.anomaly import inject_anomalies
from src.features import WARMUP_HOURS, build_features, get_feature_columns

FEATURE_SETS = {
    "original (5)": ["ratio_to_household_profile", "zscore_rolling_24h",
                     "diff_lag_24h", "diff_lag_168h", "hour"],
    "current (6)": get_feature_columns(),
}
MAX_SAMPLES = [256, 1024, 4096]
CONTAMINATION = [0.005, 0.0075, 0.01, 0.015, 0.02]
TYPES = ["spike", "sustained_overnight", "sudden_drop"]


def tune(path: str = "data/processed/hourly.parquet") -> pd.DataFrame:
    df = pd.read_parquet(path)
    train = df[df.timestamp < "2013-07-01"]
    val = df[(df.timestamp >= "2013-07-01") & (df.timestamp < "2013-10-01")]
    train_features = build_features(train)
    train_features = train_features[train_features.history_hours >= WARMUP_HOURS]
    history = train.assign(true_anomaly=0, anomaly_type="normal")
    val_sets = []
    for seed in (7, 11):
        combined = build_features(pd.concat([history, inject_anomalies(val, seed=seed, anomaly_rate=0.03)]))
        val_sets.append(combined[combined.timestamp >= "2013-07-01"])

    rows = []
    for name, cols in FEATURE_SETS.items():
        for samples in MAX_SAMPLES:
            model = IsolationForest(n_estimators=150, max_samples=samples, random_state=42, n_jobs=-1)
            model.fit(train_features[cols].fillna(0.0))
            reference = model.score_samples(train_features[cols].fillna(0.0))
            scores = [model.score_samples(v[cols].fillna(0.0)) for v in val_sets]
            for contamination in CONTAMINATION:
                # Same rule as IsolationForest(contamination=c): flag the lowest c share of training scores
                threshold = np.quantile(reference, contamination)
                per_seed = []
                for v, s in zip(val_sets, scores):
                    flag = (s < threshold) & (v.history_hours.to_numpy() >= WARMUP_HOURS)
                    truth = v.true_anomaly.to_numpy().astype(bool)
                    tp = (flag & truth).sum()
                    p, r = tp / max(flag.sum(), 1), tp / truth.sum()
                    per_seed.append([p, r, 2 * p * r / max(p + r, 1e-9)]
                                    + [flag[(v.anomaly_type == t).to_numpy()].mean() for t in TYPES])
                m = np.mean(per_seed, axis=0)
                rows.append({"features": name, "max_samples": samples, "contamination": contamination,
                             "precision": m[0], "recall": m[1], "f1": m[2], "recall_spike": m[3],
                             "recall_overnight": m[4], "recall_drop": m[5]})
    result = pd.DataFrame(rows).round(4).sort_values("f1", ascending=False)
    result.to_csv("reports/anomaly_tuning.csv", index=False)
    return result


if __name__ == "__main__":
    print(tune().head(10).to_string(index=False))
