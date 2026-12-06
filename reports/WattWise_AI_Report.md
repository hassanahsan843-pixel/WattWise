# AI2002 Semester Project Report (Path A: Software-Based)

**Project Title:** WattWise AI: Electricity Anomaly Detection and Bill Forecasting
**Group No.:** ___________________________
**Section:** _____________________________
**Member 1 (Name & Roll#):** _____________________________
**Member 2 (Name & Roll#):** _____________________________
**Member 3 (Name & Roll#):** _____________________________

---

## 1. Problem Statement and Real-World Justification
Households usually learn about their electricity use from a bill that arrives after the money is spent. A heater left on, a faulty timer or a tripped circuit can go unnoticed for weeks.

- **User:** a household bill payer with a smart meter.
- **Need:** know when usage is unusual, roughly why, what the next bill may be, and what to check.
- **Input:** half-hourly or hourly kWh readings (at least 14 days) and the tariff.
- **Processing:** feature engineering, Isolation Forest, Random Forest regression.
- **Output:** flagged hours with a short explanation, a 7 to 30 day forecast and bill estimate, and suggested actions.
- **Expected impact:** earlier detection of waste or faults and fewer surprise bills. This impact has not been measured with real users.

### 1.1 Selected path
Path A (software). Both core outputs come from trained ML models, and users interact with them through a Streamlit application.

## 2. Objectives
1. Flag abnormal hourly consumption without needing labelled historical faults.
2. Describe each flag in plain English relative to the household's usual pattern.
3. Forecast hourly consumption up to 30 days ahead and convert it into a bill estimate.
4. Suggest actions for the detected pattern.
5. Deliver all of this in a Streamlit application with input validation.

## 3. Methodology, System Architecture and Pipeline

**Methodology.** (1) Extract 50 complete households from the public dataset. (2) Clean, fill short gaps and aggregate to hourly readings; add temperature and holidays. (3) Engineer past-only features. (4) Train an Isolation Forest (anomalies) and a Random Forest (forecast). (5) Tune hyperparameters on validation periods. (6) Evaluate on later, held-out test periods against simple baselines. (7) Turn model output into explanations, a bill range and actions, and serve everything through a Streamlit application.

![System pipeline](figures/system_pipeline_diagram.png)

## 4. Dataset

**Data:** real half-hourly readings from the Kaggle dataset *Smart meters in London* (jeanmidev), derived from the Low Carbon London trial by UK Power Networks. This project uses 50 households for 2013. Anomaly **labels** do not exist in the data, so test anomalies are injected.

- **Source:** https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london
- **Related work:** the public Kaggle notebook *London smart meter analysis of half-hourly data* (nwheeler443) was used only to understand the data. It is exploratory analysis; no code from it is used in this project.
- **Selection:** from half-hourly blocks 0 to 2 (150 households), the 50 with the most complete 2013 records (at least 99.99%). Done by `src/prepare_real_data.py`.
- **Size:** 875,976 half-hourly readings, aggregated to 438,000 hourly rows.
- **Fields:** `LCLid` (household), `tstp` (timestamp), `energy(kWh/hh)`.
- **Context:** hourly London DarkSky temperature from the same dataset and UK bank holiday dates.
- **Consumption (hourly):** mean 0.770 kWh, median 0.414 kWh, maximum 18.0 kWh; some hours are zero.
- **Target:** hourly kWh for forecasting. Anomaly detection has no training labels.
- **Data limitations:** one city, one year, 50 households chosen for completeness, so they may not represent all homes.

### 4.1 Preprocessing
1. Standardise column names and types; drop duplicate timestamps.
2. Interpolate gaps of up to 3 half-hours; flag longer gaps.
3. Sum half-hours into hourly kWh.
4. Drop hours with no reading at all.
5. Join temperature and the holiday flag.

## 5. Features
All history-based features use past readings only.

**Anomaly detector (6 features):**
- `log_ratio_to_profile`: log of the reading divided by the household's usual level, the median of earlier readings in the same weekday and hour. A log ratio treats "10 times lower" as strongly as "10 times higher", so drops stand out as clearly as spikes.
- `diff_from_profile_kwh`: the reading minus that usual level, in kWh, which separates large loads from small changes in a home that uses little.
- `log_ratio_to_24h_mean`: log of the reading divided by the previous 24-hour mean.
- `diff_lag_24h`, `diff_lag_168h`: change from the same hour yesterday and last week, scaled by recent variability.
- `hour`: hour of day.

The first 7 days of any series are a warm-up: they build the baseline and are never flagged.

**Forecaster (15 features),** all computed from data before the forecast start:
- the same weekday and hour in each of the last 4 weeks, with their median and mean;
- median and mean for that hour of day over the last 28 days;
- average level over the last 7 and 28 days;
- hour, weekday, holiday flag, seasonal temperature estimate and days ahead.

## 6. Algorithms and Justification

### 6.1 Isolation Forest
Real meter data has no reliable fault labels, so an unsupervised method is needed. Isolation Forest splits the data at random; unusual points are separated in fewer splits and so receive a higher anomaly score. A fixed kWh threshold would not work, because 1 kWh can be normal at 19:00 and abnormal at 03:00.

- Input: the 6 features for one hour. Output: score and flag. Decision supported: whether to investigate that hour.
- Settings: 150 trees, 4,096 readings sampled per tree, contamination 0.01, seed 42.
- These settings and the feature set were chosen on a separate validation period (Section 6.3).

### 6.2 Random Forest Regressor
Household electricity use depends non-linearly on time of day, weekday and the home's own recent habits. A Random Forest handles this tabular input without feature scaling, trains quickly on a CPU, and its individual trees give a spread of predictions. LSTM and Prophet were considered but not implemented.

- Input: the 15 features for one future hour. Output: kWh for that hour. Predictions are never fed back as inputs.
- Training rows: for every household, a forecast start each week and up to 30 days ahead.
- Settings: 60 trees, maximum depth 16, minimum 50 samples per leaf, 10% sample per tree, 80% of the features considered at each split (chosen on validation, Section 6.3).
- The shaded range is the 10th to 90th percentile of tree predictions. It is not a calibrated confidence interval.

**Design history:** the first version predicted one hour at a time and fed predictions back as lags. On real data it was worse than repeating last week (MAE 0.593 against 0.494 on December). It was replaced by the direct design above, chosen by comparing options on November. December had therefore been seen once before the final model was scored.

### 6.3 Hyperparameter tuning
All choices were made on validation periods that come before the test period; the test months were not used.

**Isolation Forest** (`src/tune_anomaly.py`, results in `reports/anomaly_tuning.csv`): trained on January to June and validated on July to September with injected anomalies, averaged over two injection seeds. The grid was 2 feature sets x 3 sample sizes per tree (256, 1,024, 4,096) x 5 contamination values (0.005 to 0.02).

| Validation setting | Precision | Recall | F1 | Drop recall |
| :--- | :---: | :---: | :---: | :---: |
| Original 5 features, 256 samples, contamination 0.01 | 0.70 | 0.56 | 0.62 | 1% |
| **Chosen: 6 features, 4,096 samples, contamination 0.01** | **0.74** | **0.77** | **0.76** | **71%** |

Most of the gain came from the new log-ratio features: the original features measured change relative to recent variability, so a home falling from 0.4 to 0 kWh did not look unusual. Larger samples per tree helped a little more.

**Random Forest** (`src/tune_forecast.py`, results in `reports/forecast_tuning.csv`): trained on data up to 1 November and validated on the following 30 days. The grid was minimum leaf size (20, 50, 100, 200, 400) x sample per tree (10%, 20%) x share of features per split (33%, 50%, 80%). Validation MAE varied only between 0.389 and 0.391 kWh across all 30 settings, so the forecaster is not sensitive to these settings. The setting with the lowest RMSE was kept; the test result is practically unchanged (RMSE 0.7286 against 0.7276 before tuning).

## 7. Implementation
- `src/preprocess.py`, `src/features.py`: cleaning, upload validation and features.
- `src/anomaly.py`, `src/forecast.py`: models and evaluation.
- `src/bill.py`, `src/explain.py`, `src/recommend.py`: tariff arithmetic, rule-based explanations and action mapping. These are post-processing, not ML.
- `src/run_pipeline.py`: rebuilds processed data, models, metrics and figures.
- `src/prepare_real_data.py`: extracts the 50 households from the Kaggle download; `src/tune_anomaly.py`, `src/tune_forecast.py`: validation tuning; `src/learning_curve.py`: data-size check.
- `app/app.py`, `app/theme.py`: Streamlit dashboard with eight tabs: overview, a live monitor that replays readings hour by hour with alerts, anomalies, forecast and bill, actions, a usage explorer (weekly heatmap, load duration curve, temperature relationship), model performance with tuning charts, and project information.

## 8. Testing
16 automated tests in `tests/` pass. They cover cleaning, resampling, features, model outputs, bill arithmetic, upload rejection of invalid files, absence of future values in anomaly features, and forecast history features staying within one household. Sample valid, anomalous and invalid CSV files are in `data/sample_test_files/`. Details are in `reports/testing_evidence.md`.

## 9. Results

### 9.1 Anomaly detection
Chronological split: first 75% of the year for training, last 25% (109,500 hours) for testing. Synthetic anomalies (3% of test rows) provide the ground truth.

| Model | Precision | Recall | F1-Score | True Positives | False Positives | False Negatives |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Isolation Forest (WattWise) | **0.7833** | **0.7747** | **0.7790** | 2,545 | 704 | 740 |
| Rolling Z-Score Baseline | 0.4221 | 0.4463 | 0.4339 | 1,466 | 2,007 | 1,819 |

| Anomaly Type | Injected | Isolation Forest Recall | Z-Score Recall |
| :--- | :---: | :---: | :---: |
| Spike | 1,095 | 95.9% | 89.2% |
| High overnight usage | 1,095 | 53.9% | 39.4% |
| Sudden daytime drop | 1,095 | 82.7% | 5.2% |

![Anomaly timeline](figures/anomaly_detection_timeline.png)

![Anomaly score distribution](figures/anomaly_score_distribution.png)

**Interpretation and error analysis:** Isolation Forest beats the baseline on precision, recall and F1 (0.78 against 0.43). Tuning raised its test F1 from 0.62 to 0.78, and sudden-drop recall from 1.6% to 82.7%, while the Z-score baseline still finds only 5% of drops. **The cost is high overnight usage: recall fell from 69.9% to 53.9%**, so it is now the weakest type. The model still misses 23% of injected anomalies, and about 22% of its flags are counted as false alarms, although some may be genuine unusual events that have no label.

### 9.2 Forecasting
The model is trained on data before the last 30 days and forecasts all 720 hours for all 50 households, with no access to actual test values or test-period weather. Hours with no reading are not scored. WAPE is total absolute error divided by total consumption.

| Model | MAE (kWh) | RMSE (kWh) | WAPE | Mean 30-day energy cost error |
| :--- | :---: | :---: | :---: | :---: |
| Random Forest | **0.4009** | **0.7286** | **43.6%** | **£24.30** |
| Repeat last week | 0.4938 | 0.9270 | 53.7% | £26.72 |
| 4-week median | 0.4189 | 0.7892 | 45.6% | £30.61 |

![Forecast against actual](figures/forecast_actual_vs_predicted.png)

**Interpretation:** the Random Forest has the lowest error on every measure: MAE is 19% below repeating last week and 4% below the 4-week median. Errors are still large (WAPE 44%) because a single home's hour-by-hour use is very irregular. Peaks are usually under-predicted.

### 9.3 Is the training data enough?
To check whether more data would help, both models were retrained on 10, 20, 35 and 50 randomly chosen households and always tested on all 50 (`src/learning_curve.py`, `reports/learning_curve.csv`).

| Households for training | Anomaly training hours | Anomaly F1 | Forecast training rows | Forecast MAE (kWh) |
| :---: | :---: | :---: | :---: | :---: |
| 10 | 65,700 | 0.674 | 325,440 | 0.416 |
| 20 | 131,400 | 0.771 | 650,880 | 0.415 |
| 35 | 229,950 | 0.776 | 1,139,040 | 0.400 |
| 50 | 328,500 | **0.779** | 1,627,200 | **0.401** |

Both curves level off after about 35 households: going from 35 to 50 changes F1 by 0.003 and MAE by 0.001. More households from the same dataset would therefore add little; what limits accuracy is the irregularity of individual homes and the lack of real fault labels, not the amount of data.

**Compute.** Training both final models takes about 24 seconds on an ordinary laptop CPU (6 s for the Isolation Forest, 18 s for the Random Forest). Tree ensembles do not use a GPU, so a cloud notebook such as Google Colab would not change the models or the results.

### 9.4 Qualitative behaviour
In the anomalous sample file (real readings with injected faults), the spike and all 8 high overnight hours are flagged, plus one real 2.7 kWh midday reading. In the unmodified file only that same reading is flagged.

## 10. Limitations
1. 50 households in one city for one year; households were chosen for completeness.
2. No real fault labels: anomaly scores rely on injected anomalies. Overnight anomalies are injected as separate hours.
3. High overnight usage is found only 54% of the time, and the injected anomalies may be easier or harder than real faults.
4. Forecast error is high for individual hours; the bill range is approximate.
5. Future temperature is a seasonal estimate, not a weather forecast.
6. The first 7 days of a series cannot be flagged.
7. Explanations are rules about deviations, not appliance-level causes; savings figures are assumptions.
8. Saved production models are trained on the full year, so analysis of bundled households is retrospective. Reported metrics come from separate models trained without the test period.
9. If the sensitivity slider is changed, the app refits Isolation Forest on the selected data.
10. Tariff defaults (£0.28 per kWh, £0.60 per day) are editable assumptions, applied to 2013 consumption.

## 11. Conclusion
WattWise AI shows a complete path from real smart meter readings to anomaly flags, forecasts, bill estimates and suggested actions in a Streamlit application. Both models beat their simple baselines; tuning on validation data raised anomaly F1 from 0.62 to 0.78. Overnight anomalies and forecasting individual hours remain hard.
