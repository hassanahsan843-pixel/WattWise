# WattWise AI: Testing Evidence & Reliability Documentation

**Evaluation Criterion 7:** Testing & Reliability (12 Marks)  
- Tests multiple representative inputs (3 marks)
- Tests invalid / boundary cases (2 marks)
- Provides testing evidence (5 marks)
- Consistent outputs (2 marks)

---

## 1. Test Suite Overview
The WattWise AI test suite is automated using `pytest` and contains **16 automated test functions** covering unit, integration, boundary, and regression cases.

### Test Matrix

| Test Module | Test Name | Target Function | Category | Status |
| :--- | :--- | :--- | :--- | :---: |
| `test_explain_recommend.py` | `test_night_spike_explanation_and_recommendation` | `explain_anomaly`, `recommend` | Representative (Spike) | **PASSED** |
| `test_explain_recommend.py` | `test_sustained_baseload_explanation_and_recommendation` | `explain_anomaly`, `recommend` | Representative (Baseload) | **PASSED** |
| `test_explain_recommend.py` | `test_evening_peak_explanation_and_recommendation` | `explain_anomaly`, `recommend` | Representative (Peak) | **PASSED** |
| `test_explain_recommend.py` | `test_weather_related_explanation_and_recommendation` | `explain_anomaly`, `recommend` | Representative (Freezing) | **PASSED** |
| `test_explain_recommend.py` | `test_sudden_drop_explanation_and_recommendation` | `explain_anomaly`, `recommend` | Representative (Drop) | **PASSED** |
| `test_explain_recommend.py` | `test_normal_row_returns_no_recommendations` | `recommend` | Baseline (Zero false alarms) | **PASSED** |
| `test_pipeline.py` | `test_preprocessing_cleaning` | `clean` | Data Integrity (Gaps/Dups) | **PASSED** |
| `test_pipeline.py` | `test_resampling_hourly_and_daily` | `resample_readings` | Energy Conservation | **PASSED** |
| `test_pipeline.py` | `test_feature_engineering` | `build_features` | Lags & Profile Ratio | **PASSED** |
| `test_pipeline.py` | `test_anomaly_model_training_and_scoring` | `score` | Bounded $[0, 1]$ Output | **PASSED** |
| `test_pipeline.py` | `test_forecast_shape_and_uncertainty_bounds` | `predict` | Horizon & Uncertainty | **PASSED** |
| `test_pipeline.py` | `test_bill_estimation_and_avoidable_cost` | `estimate_bill` | Financial Formula Math | **PASSED** |
| `test_pipeline.py` | `test_app_input_validation_rules` | `prepare_upload` | Boundary Rejections | **PASSED** |
| `test_pipeline.py` | `test_features_do_not_use_future_values` | `build_features` | Leakage check | **PASSED** |
| `test_pipeline.py` | `test_forecast_lags_stay_within_household` | `make_forecast_features` | Multi-household | **PASSED** |
| `test_pipeline.py` | `test_sample_fixtures_representative_and_boundaries` | File Fixtures | Fixture File Integrity | **PASSED** |

---

## 2. Representative and Boundary Test Fixtures
Located in `data/sample_test_files/`:

1. **`representative_valid_household_30d.csv`**:
   - 30 real days (1,440 half-hourly readings) of household MAC000002, May 2013.
   - Observed: loads and forecasts; 1 hour flagged (a real 2.7 kWh midday reading).

2. **`representative_anomalous_household.csv`**:
   - The same days with an injected spike on 19 May and high overnight usage on 22 and 23 May.
   - Observed: 10 hours flagged: the spike, all 8 overnight hours and the same real midday reading.

3. **`boundary_invalid_too_short_5d.csv`**:
   - Boundary condition: spans only 5 days ($< 14$ days required to construct 168-hour weekly lag).
   - Expected Output: Streamlit app displays a clear error notification and halts inference without crashing:
     `❌ Validation Error: Dataset span is only 5.0 days. WattWise AI requires at least 14 continuous days...`

4. **`boundary_invalid_missing_columns.csv`**:
   - Boundary condition: missing required `kwh` or `energy(kWh/hh)` column.
   - Expected Output: App catches missing schema and reports exact missing columns.

5. **`boundary_invalid_empty.csv`**:
   - Boundary condition: 0-byte or 0-row empty file.
   - Expected Output: Catches empty data and prompts user to upload a valid file.

---

## 3. Test Run (`pytest -v`, Python 3.12.10, pytest 9.2.0, abridged)

```text
tests/test_explain_recommend.py::test_night_spike_explanation_and_recommendation PASSED
tests/test_explain_recommend.py::test_sustained_baseload_explanation_and_recommendation PASSED
tests/test_explain_recommend.py::test_evening_peak_explanation_and_recommendation PASSED
tests/test_explain_recommend.py::test_weather_related_explanation_and_recommendation PASSED
tests/test_explain_recommend.py::test_sudden_drop_explanation_and_recommendation PASSED
tests/test_explain_recommend.py::test_normal_row_returns_no_recommendations PASSED
tests/test_pipeline.py::test_preprocessing_cleaning PASSED
tests/test_pipeline.py::test_resampling_hourly_and_daily PASSED
tests/test_pipeline.py::test_feature_engineering PASSED
tests/test_pipeline.py::test_anomaly_model_training_and_scoring PASSED
tests/test_pipeline.py::test_forecast_shape_and_uncertainty_bounds PASSED
tests/test_pipeline.py::test_bill_estimation_and_avoidable_cost PASSED
tests/test_pipeline.py::test_app_input_validation_rules PASSED
tests/test_pipeline.py::test_features_do_not_use_future_values PASSED
tests/test_pipeline.py::test_forecast_lags_stay_within_household PASSED
tests/test_pipeline.py::test_sample_fixtures_representative_and_boundaries PASSED
16 passed in 3.23s
```

---

## 4. Consistency
- Random seeds are fixed for both models, anomaly injection and the sample files.
- Splits are chronological.
