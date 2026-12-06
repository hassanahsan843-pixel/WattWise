# WattWise AI
### Electricity anomaly detection and bill forecasting

AI2002 Artificial Intelligence, Path A (Software-Based)

**Group No.:** ______________  **Section:** ______________

**Member 1 (Name & Roll#):** ______________________________

**Member 2 (Name & Roll#):** ______________________________

**Member 3 (Name & Roll#):** ______________________________

---

## Problem and Motivation
- Bills arrive after the electricity has been used.
- Faults and appliances left on can go unnoticed for weeks.
- Charts show usage but do not say which hours are unusual.
- **User:** a household bill payer with a smart meter.

---

## Proposed Solution
1. Flag unusual hours (Isolation Forest).
2. Explain each flag against the usual pattern.
3. Forecast 7 to 30 days and estimate the bill (Random Forest).
4. Suggest what to check.
5. All inside a Streamlit app.

---

## Pipeline

![System pipeline](figures/system_pipeline_diagram.png)

---

## Dataset
- **Real data:** Smart meters in London (Kaggle), Low Carbon London trial.
- 50 households with the most complete 2013 records.
- 875,976 half-hourly readings, 438,000 hourly rows.
- Fields: household, timestamp, kWh; plus London weather and holidays.
- Preprocessing: types, duplicates, short-gap interpolation, hourly totals.
- No fault labels, so test anomalies are injected.

---

## AI/ML Techniques

| Model | Why | Input and output |
| :--- | :--- | :--- |
| Isolation Forest | No fault labels exist | 6 deviation features to anomaly score and flag |
| Random Forest | Non-linear, fast, gives tree spread | 15 past-usage and calendar features to hourly kWh |

Baselines: rolling 3-sigma Z-score; repeat last week and 4-week median.

---

## Implementation
- Modular Python in `src/`; 8-tab Streamlit dashboard in `app/` with a live replay monitor.
- 150 isolation trees, 4,096 samples each, contamination 0.01.
- 60 regression trees, depth 16, direct 30-day forecasting.
- Explanations and recommendations are rules applied to model output.

---

## Hyperparameter Tuning
Chosen on validation periods only (test months untouched).

| Isolation Forest (validation) | F1 | Drop recall |
| :--- | :---: | :---: |
| Before: 5 features, 256 samples | 0.62 | 1% |
| **After: + log-ratio features, 4,096 samples** | **0.76** | **71%** |

- 30 grid settings: contamination, sample size, feature set.
- Random Forest: 30 settings tried; MAE varied only 0.389 to 0.391, so the model is stable.

---

## Testing
- 16 automated tests pass.
- Valid, anomalous and invalid sample CSV files.
- Rejected inputs: missing columns, empty file, less than 14 days.
- Checks that features use no future values and households do not mix.

---

## Results: Anomaly Detection
Test: last 3 months, 3,285 injected anomalies.

| Model | Precision | Recall | F1-Score | True Positives | False Positives | False Negatives |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Isolation Forest (WattWise) | **0.7833** | **0.7747** | **0.7790** | 2,545 | 704 | 740 |
| Rolling Z-Score Baseline | 0.4221 | 0.4463 | 0.4339 | 1,466 | 2,007 | 1,819 |

| Anomaly Type | Injected | Isolation Forest Recall | Z-Score Recall |
| :--- | :---: | :---: | :---: |
| Spike | 1,095 | 95.9% | 89.2% |
| High overnight usage | 1,095 | 53.9% | 39.4% |
| Sudden daytime drop | 1,095 | 82.7% | 5.2% |

Tuning raised test F1 from 0.62 to 0.78; overnight usage is now the weakest type.

---

## Results: 30-Day Forecast
December 2013, all 50 households.

| Model | MAE (kWh) | RMSE (kWh) | WAPE | Mean 30-day energy cost error |
| :--- | :---: | :---: | :---: | :---: |
| Random Forest | **0.4009** | **0.7286** | **43.6%** | **£24.30** |
| Repeat last week | 0.4938 | 0.9270 | 53.7% | £26.72 |
| 4-week median | 0.4189 | 0.7892 | 45.6% | £30.61 |

![Forecast against actual](figures/forecast_actual_vs_predicted.png)

---

## Is the Data Enough?
Retrained on 10 to 50 households, always tested on all 50.

| Households | Training hours (anomaly) | Anomaly F1 | Forecast MAE |
| :---: | :---: | :---: | :---: |
| 10 | 65,700 | 0.674 | 0.416 |
| 20 | 131,400 | 0.771 | 0.415 |
| 35 | 229,950 | 0.776 | 0.400 |
| 50 | 328,500 | **0.779** | **0.401** |

- Scores level off: more data would add little.
- 1.6 million forecast training rows; full training takes about 24 s on a laptop CPU (no GPU needed).

---

## Qualitative Result

![Anomaly timeline](figures/anomaly_detection_timeline.png)

---

## Live Demonstration
1. Select a household, or upload the anomalous sample CSV.
2. Set tariff, sensitivity and horizon.
3. Click **Run Full Analysis**.
4. Review the 8 tabs, including the Live Monitor replay with alerts.

---

## Limitations
- 50 London homes, one year.
- No real fault labels; anomalies are injected.
- High overnight usage is found only 54% of the time.
- Hourly forecast error is still high (WAPE 44%).
- First 7 days of a series are not flagged.
- Savings figures are assumptions.

---

## Conclusion
- Working end-to-end ML application on real smart meter data.
- Anomaly F1 0.78 against 0.43 for the baseline (0.62 before tuning).
- Forecast MAE 0.40 kWh against 0.49 for repeating last week.
- Next steps: more households, real fault labels, better overnight detection.
