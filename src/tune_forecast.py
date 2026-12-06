"""
tune_forecast.py - Choose the Random Forest forecaster's hyperparameters on a validation month.

Train: Jan 2013 - 1 Nov 2013. Validation: the 30 days from 2 Nov 2013.
The final test period (December) is never used here.
Run with: python -m src.tune_forecast
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.forecast import (_calendar, _hourly_series, _origin_features,
                          get_forecast_feature_cols, make_forecast_features)

CUT = pd.Timestamp("2013-11-02")
GRID = [
    {"min_samples_leaf": leaf, "max_samples": frac, "max_features": mf}
    for leaf in (20, 50, 100, 200, 400) for frac in (0.1, 0.2) for mf in (0.33, 0.5, 0.8)
]


def tune(path: str = "data/processed/hourly.parquet", tariff: float = 0.28) -> pd.DataFrame:
    df = pd.read_parquet(path).dropna(subset=["kwh"])
    train = df[df.timestamp < CUT]
    val = df[(df.timestamp >= CUT) & (df.timestamp < CUT + pd.Timedelta(days=30))]
    hours = pd.date_range(CUT, periods=720, freq="1h")
    calendar = _calendar(hours)

    rows_train = make_forecast_features(train)
    cols = get_forecast_feature_cols()
    x_train, y_train = rows_train[cols].to_numpy(), rows_train["kwh"].to_numpy()

    x_val, y_val = [], []
    for household, group in train.groupby("household_id"):
        full = pd.date_range(group.timestamp.min(), CUT - pd.Timedelta(hours=1), freq="1h")
        x_val.append(_origin_features(_hourly_series(group).reindex(full).to_numpy(), calendar).to_numpy())
        truth = val[val.household_id == household].set_index("timestamp")["kwh"]
        y_val.append(truth.reindex(hours).to_numpy())
    x_val, y_val = np.concatenate(x_val), np.stack(y_val)
    seen = ~np.isnan(y_val)

    rows = []
    for params in GRID:
        model = RandomForestRegressor(n_estimators=60, max_depth=16, random_state=42, n_jobs=-1, **params)
        model.fit(x_train, y_train)
        pred = np.maximum(model.predict(x_val), 0).reshape(y_val.shape)
        err = pred[seen] - y_val[seen]
        cost = np.abs(np.where(seen, pred - np.nan_to_num(y_val), 0).sum(axis=1)).mean() * tariff
        rows.append({**params, "MAE": np.abs(err).mean(), "RMSE": np.sqrt((err ** 2).mean()),
                     "WAPE (%)": np.abs(err).sum() / y_val[seen].sum() * 100, "cost_error_gbp": cost})
    result = pd.DataFrame(rows).round(4).sort_values("RMSE")
    result.to_csv("reports/forecast_tuning.csv", index=False)
    return result


if __name__ == "__main__":
    print(tune().head(10).to_string(index=False))
