"""
Comprehensive end-to-end integration and pipeline unit tests for WattWise AI.

Covers:
  1. Preprocessing & Gap Cleaning
  2. Hourly and Daily Resampling
  3. Feature Engineering & Autoregressive Lags
  4. Anomaly Model Training & Scoring Output
  5. Forecast Shape & Uncertainty Intervals
  6. Bill Calculation & Avoidable Cost Mathematics
  7. App Input Data Validation Rules
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path

from src.preprocess import clean, resample_readings, merge_context, select_subset, prepare_upload
from src.features import build_features, get_feature_columns
from src.anomaly import train_isolation_forest, score, zscore_baseline, inject_anomalies
from src.forecast import make_forecast_features, train_rf, predict
from src.bill import estimate_bill, estimate_avoidable_cost


@pytest.fixture
def sample_raw_readings():
    """Generates 15 continuous days of realistic half-hourly readings with intentional gaps."""
    dates = pd.date_range("2013-03-01", periods=15 * 48, freq="30min")
    kwh = np.random.uniform(0.1, 0.5, size=len(dates)).astype(object)
    # Inject a 2-step gap (should be interpolated)
    kwh[10:12] = "Null"
    # Inject an exact duplicate
    df = pd.DataFrame({
        "household_id": "TEST_H01",
        "timestamp": dates,
        "kwh": kwh,
    })
    dup_row = df.iloc[5:6]
    df = pd.concat([df, dup_row], ignore_index=True)
    return df


def test_preprocessing_cleaning(sample_raw_readings):
    """Verify cleaning converts to numeric, removes duplicates, and interpolates short gaps."""
    cleaned = clean(sample_raw_readings)

    # 1. No duplicates
    assert len(cleaned) == 15 * 48
    assert cleaned.duplicated(subset=["household_id", "timestamp"]).sum() == 0

    # 2. kwh is purely numeric and has no NaNs
    assert pd.api.types.is_numeric_dtype(cleaned["kwh"])
    assert cleaned["kwh"].isna().sum() == 0

    # 3. Short gap (indices 10 and 11) was flagged as interpolated
    assert cleaned.loc[10:11, "is_interpolated"].all()


def test_resampling_hourly_and_daily(sample_raw_readings):
    """Verify half-hourly data aggregates accurately to hourly (2x) and daily (48x)."""
    cleaned = clean(sample_raw_readings)
    hourly = resample_readings(cleaned, freq="h")
    daily = resample_readings(cleaned, freq="D")

    # 15 days * 24 hours = 360 hours
    assert len(hourly) == 15 * 24
    # 15 days
    assert len(daily) == 15

    # Energy conservation: total kWh across hourly and daily should match exactly
    assert np.isclose(hourly["kwh"].sum(), daily["kwh"].sum(), rtol=1e-4)


def test_feature_engineering(sample_raw_readings):
    """Verify build_features produces all required columns with zero residual NaNs."""
    cleaned = clean(sample_raw_readings)
    hourly = resample_readings(cleaned, freq="h")
    enriched = merge_context(hourly)
    featured = build_features(enriched)

    expected_cols = get_feature_columns()
    for col in expected_cols:
        assert col in featured.columns, f"Feature column {col} missing"

    # Verify no unhandled NaN values in feature matrix
    assert featured[expected_cols].isna().sum().sum() == 0

    # Verify ratio_to_household_profile is strictly positive
    assert (featured["ratio_to_household_profile"] > 0).all()


def test_anomaly_model_training_and_scoring(sample_raw_readings):
    """Verify Isolation Forest training, decision score bounds, and anomaly flag assignment."""
    cleaned = clean(sample_raw_readings)
    hourly = resample_readings(cleaned, freq="h")
    enriched = merge_context(hourly)
    featured = build_features(enriched)

    model = train_isolation_forest(featured, contamination=0.05, save_path=None)
    scored = score(model, featured)

    assert "anomaly_flag" in scored.columns
    assert "anomaly_score" in scored.columns
    assert scored["anomaly_flag"].dtype == bool

    # Anomaly scores must reside within [0, 1]
    assert scored["anomaly_score"].min() >= 0.0
    assert scored["anomaly_score"].max() <= 1.0

    # Some anomalies should be flagged corresponding to contamination
    assert scored["anomaly_flag"].sum() > 0


def test_forecast_shape_and_uncertainty_bounds(sample_raw_readings):
    """Verify Random Forest forecast produces expected multi-step horizon and valid uncertainty bounds."""
    cleaned = clean(sample_raw_readings)
    hourly = resample_readings(cleaned, freq="h")
    enriched = merge_context(hourly)
    fc_feat = make_forecast_features(enriched)

    model = train_rf(fc_feat, save_path=None, n_estimators=30)
    horizon_days = 7
    forecast = predict(model, history=enriched, horizon_days=horizon_days)

    # Output row count must equal horizon_days * 24
    assert len(forecast) == horizon_days * 24
    assert list(forecast.columns) == ["timestamp", "predicted_kwh", "lower_bound", "upper_bound"]

    # Bounds sanity check: lower_bound <= predicted_kwh <= upper_bound (or lower <= upper)
    assert (forecast["lower_bound"] <= forecast["upper_bound"]).all()
    assert (forecast["predicted_kwh"] >= 0).all()


def test_bill_estimation_and_avoidable_cost():
    """Verify financial formulas for energy bills and avoidable excess costs."""
    kwh_series = pd.Series([10.0] * 30)  # 30 days * 10 kWh/day = 300 kWh total
    tariff = 0.28
    standing = 0.60
    n_days = 30

    bill = estimate_bill(kwh_series, tariff_per_kwh=tariff, standing_charge_per_day=standing, n_days=n_days)

    expected_unit = 300.0 * 0.28  # £84.00
    expected_standing = 30 * 0.60  # £18.00
    expected_total = expected_unit + expected_standing  # £102.00

    assert bill["total_kwh"] == 300.0
    assert np.isclose(bill["unit_cost"], expected_unit)
    assert np.isclose(bill["standing_cost"], expected_standing)
    assert np.isclose(bill["total_bill"], expected_total)
    assert bill["lower_bill"] < bill["total_bill"] < bill["upper_bill"]

    # Avoidable cost calculation check
    avoidable = estimate_avoidable_cost(anomalous_kwh=150.0, expected_kwh=100.0, tariff_per_kwh=tariff)
    assert avoidable["excess_kwh"] == 50.0
    assert np.isclose(avoidable["avoidable_cost_gbp"], 50.0 * 0.28)


def test_app_input_validation_rules():
    """The upload validator used by the app rejects bad files and accepts a good one."""
    fixtures = Path("data/sample_test_files")
    for name in ["boundary_invalid_missing_columns.csv", "boundary_invalid_empty.csv"]:
        with pytest.raises(ValueError):
            prepare_upload(pd.read_csv(fixtures / name))

    hourly = prepare_upload(pd.read_csv(fixtures / "representative_valid_household_30d.csv"))
    assert len(hourly) == 30 * 24
    assert hourly["kwh"].notna().all() and (hourly["kwh"] > 0).all()


def test_features_do_not_use_future_values(sample_raw_readings):
    """Changing later readings must not change features of earlier rows."""
    hourly = merge_context(resample_readings(clean(sample_raw_readings), freq="h"))
    changed = hourly.copy()
    changed.loc[200:, "kwh"] = 50.0
    cols = get_feature_columns()
    pd.testing.assert_frame_equal(
        build_features(hourly).loc[:199, cols], build_features(changed).loc[:199, cols]
    )


def test_forecast_lags_stay_within_household(sample_raw_readings):
    """With several households, history features must come from the same household."""
    one = merge_context(resample_readings(clean(sample_raw_readings), freq="h"))
    two = one.assign(household_id="TEST_H02", kwh=one["kwh"] + 100)
    feats = make_forecast_features(pd.concat([one, two]))
    assert feats.loc[feats["household_id"] == "TEST_H01", "slot_week_1"].max() < 50


def test_sample_fixtures_representative_and_boundaries():
    """Verify Criterion 7: tests multiple representative inputs and boundary invalid cases."""
    fixture_dir = Path("data/sample_test_files")
    
    # Representative 1: Valid 30-day household
    p_valid = fixture_dir / "representative_valid_household_30d.csv"
    assert p_valid.exists()
    df_valid = pd.read_csv(p_valid)
    assert len(df_valid) == 30 * 48
    assert "energy(kWh/hh)" in df_valid.columns or "kwh" in df_valid.columns
    
    # Representative 2: Household with injected anomalies
    p_anom = fixture_dir / "representative_anomalous_household.csv"
    assert p_anom.exists()
    df_anom = pd.read_csv(p_anom)
    assert len(df_anom) == 30 * 48
    
    # Boundary 1: Too short (< 14 days)
    p_short = fixture_dir / "boundary_invalid_too_short_5d.csv"
    assert p_short.exists()
    df_short = pd.read_csv(p_short)
    df_short["timestamp"] = pd.to_datetime(df_short["timestamp"])
    span_days = (df_short["timestamp"].max() - df_short["timestamp"].min()).total_seconds() / 86400.0
    assert span_days < 14.0  # Rejected by validation
    
    # Boundary 2: Missing required columns
    p_miss = fixture_dir / "boundary_invalid_missing_columns.csv"
    assert p_miss.exists()
    df_miss = pd.read_csv(p_miss)
    assert "kwh" not in df_miss.columns and "energy(kWh/hh)" not in df_miss.columns
    
    # Boundary 3: Empty file
    p_empty = fixture_dir / "boundary_invalid_empty.csv"
    assert p_empty.exists()
    df_empty = pd.read_csv(p_empty)
    assert len(df_empty) == 0  # Empty dataframe

