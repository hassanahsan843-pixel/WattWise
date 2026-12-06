# WattWise AI: Viva Examination & Live Modification Guide

**Course:** AI2002 Artificial Intelligence  
**Target Rubric Items:**
- **Criterion 8:** Individual Viva (10 Marks)
  - Explains algorithm and its role (3 marks)
  - Traces input through preprocessing and prediction (3 marks)
  - Answers technical questions (4 marks)
- **Criterion 9:** Live Modification (10 Marks)
  - Independent coding ability. Runtime changes.
- **Criterion 11:** Overall Technical Demonstration (10 Marks)
  - Successfully demonstrates actual working ML solution (5 marks)
  - Independently explains key implementation decisions during demonstration (5 marks)

---

## Part 1: Individual Viva - Algorithm Role & Code Trace

### 1.1 The Role of Each Algorithm in WattWise AI

#### Q: Why does WattWise AI use two distinct Machine Learning models?
> **Answer:** Smart meter energy intelligence requires two fundamentally different analytical capabilities:
> 1. **Isolation Forest (Unsupervised Anomaly Detection):** Identifies historical abnormal consumption events (e.g., equipment faults, thermostat malfunctions, forgotten space heaters) where ground-truth labels do not exist.
> 2. **Random Forest Regressor (Supervised Direct Forecaster):** Projects future hourly electricity demand (up to 720 hours ahead, directly) using recent weekly and daily usage patterns and the calendar to forecast utility bills.
> 
> *Key principle:* The application is NOT a rule-based dashboard. The anomalies and forecast outputs originate directly from trained ML estimators.

---

### 1.2 End-to-End Code Trace (input to output)

1. `preprocess.prepare_upload`: checks columns, parses types, `clean` fills gaps of up to 3 half-hours, `resample_readings` sums to hourly, `merge_context` adds temperature and holidays.
2. `features.build_features`: past-only profile median, rolling statistics and lags.
3. `anomaly.score`: Isolation Forest on `log_ratio_to_profile`, `diff_from_profile_kwh`, `log_ratio_to_24h_mean`, `diff_lag_24h`, `diff_lag_168h`, `hour`. The first 168 hours are never flagged.
4. `explain.explain_anomaly` and `recommend.recommend`: rules applied to flagged hours.
5. `forecast.predict`: Random Forest predicts each future hour directly from the last 4 weeks of usage and the calendar; predictions are not fed back.
6. `bill.estimate_bill`: kWh x unit rate + days x standing charge.

---

## Part 2: Top 10 Technical Viva Questions & Model Answers

### Q1: Why use Isolation Forest instead of One-Class SVM or an Autoencoder?
> **Answer:** 
> 1. Isolation Forest scales linearly $\mathcal{O}(n)$, and trains quickly on hundreds of thousands of rows, whereas One-Class SVM has quadratic/cubic complexity $\mathcal{O}(n^2)$ and is computationally prohibitive.
> 2. Autoencoders require heavy deep learning frameworks, hyperparameter tuning of latent dimensions, and extensive calibration.
> 3. Isolation Forest specifically exploits isolation rather than distance measures, so it needs no distance metric or feature scaling.

### Q2: How did you prevent data leakage?
> Splits are chronological. Rolling values and the household profile median use `shift(1)`, so a row never sees itself or the future. A test changes future values and checks earlier features stay the same. Features, sample size and contamination were chosen on July to September, and forecaster settings on November, not on the test months.

### Q3: How do you evaluate anomaly detection without labels?
> We inject spikes, high overnight readings and daytime drops into the test period and measure precision, recall and F1 against a rolling Z-score baseline.

### Q4: How does Isolation Forest compare with the Z-score baseline?
> F1 0.78 against 0.43, precision 0.78 against 0.42, recall 0.77 against 0.45. Spikes 96%, sudden drops 83%, high overnight usage 54%.

**Q: How did you tune the models? Did you fine-tune?**
> Fine-tuning applies to pretrained networks; we train from scratch and tune hyperparameters on validation periods before the test period. For Isolation Forest we searched 2 feature sets, 3 sample sizes and 5 contamination values on July to September (`src/tune_anomaly.py`). Adding log-ratio features raised validation F1 from 0.62 to 0.76 and drop recall from 1% to 71%. For the Random Forest we tried 30 settings on November (`src/tune_forecast.py`); MAE moved only between 0.389 and 0.391, so it is not sensitive to them.

**Q: Why did drop detection improve so much?**
> The old features divided the change by recent variability, so a fall from 0.4 to 0 kWh in a variable home looked ordinary. A log ratio treats "10 times lower" as strongly as "10 times higher". The trade-off is that overnight recall fell from 70% to 54%.

### Q4b: Is this real data?
> Yes: 50 London households for 2013 from the Low Carbon London trial (via Kaggle). The test anomalies are injected because the data has no fault labels.

### Q4c: Why is the forecaster direct and not recursive?
> The recursive version fed predictions back as inputs, errors built up, and on real data it did worse than repeating last week. The direct version uses only past observed values. We chose it on November and report December: MAE 0.40 against 0.49.

### Q5: How do you obtain uncertainty bounds from Random Forest?
> **Answer:** Random Forest is an ensemble of $B$ independent decision trees (e.g. $B=60$). For any feature vector $x$, each tree $b$ outputs an individual prediction $\hat{y}_b(x)$. Rather than only computing the mean $\frac{1}{B}\sum \hat{y}_b(x)$, we extract the distribution of tree predictions: the $10^{\text{th}}$ percentile forms the lower bound, and the $90^{\text{th}}$ percentile forms the upper bound.

---

**Q: Was the model trained on Google Colab? Is the data enough?**
> Training ran locally on a laptop CPU. Colab mainly offers a free GPU, which helps neural networks; Isolation Forest and Random Forest are tree ensembles that run on the CPU and do not use a GPU, so Colab would give exactly the same models. Where training runs says nothing about how much data was used. We used 875,976 real half-hourly readings (438,000 hours) from 50 households; the forecaster learns from 1.6 million rows. Our learning curve shows the scores level off: F1 0.776 at 35 households and 0.779 at 50, MAE 0.400 and 0.401. Full training takes about 24 seconds.

**Q: Is the Live Monitor tab connected to a real meter?**
> No. It replays the household's recorded readings hour by hour, the way a meter would send them, and shows the score the trained Isolation Forest gave each hour. It uses a Streamlit fragment that reruns every second, so only that panel refreshes. "Jump to next anomaly" moves the replay to 12 hours before the next flagged hour.

## Part 3: Live Modification Exercises (Criterion 9 - 10 Marks)

During the viva/demo, the evaluator may say: *"Modify the code right now to do X and show me the result."* Here are the exact solutions:

---

### Modification Task 1: "Change the anomaly sensitivity"
- In the app, move the **Anomaly sensitivity (contamination)** slider (the model is refitted on the selected data).
- In code, change the default `0.01` (third number) in `st.sidebar.slider("Anomaly sensitivity (contamination)", 0.001, 0.05, 0.01, ...)` in `app/app.py`, or the default in `src/anomaly.py` and rerun `python -m src.run_pipeline`.
- Explanation: a higher contamination lowers the bar for calling a point an outlier, so more hours are flagged. It does not change the trees.

---

### Modification Task 2: "Add a 48-hour lag to the anomaly detector"
1. In `src/features.py`, after `lag_168h` is created: `grp["lag_48h"] = grp["kwh"].shift(48)`.
2. Next to the other fills: `grp["lag_48h"] = grp["lag_48h"].fillna(grp["profile_median"])`.
3. Add `"lag_48h"` to the list in `get_feature_columns()`.
4. Rerun `python -m src.run_pipeline` (the saved model must be retrained), then `pytest`.

---

### Modification Task 3: "Implement a Two-Tier Day / Night Economy-7 Tariff"
**File to modify:** `src/bill.py`
Replace `estimate_bill()` computation:
```python
def estimate_economy7_bill(hourly_kwh, timestamps, day_rate=0.32, night_rate=0.18, standing=0.60):
    total_cost = 0.0
    for kwh, ts in zip(hourly_kwh, timestamps):
        hour = pd.to_datetime(ts).hour
        # Night rate between 00:00 and 07:00
        rate = night_rate if (0 <= hour < 7) else day_rate
        total_cost += kwh * rate
    days = max(1.0, len(hourly_kwh) / 24.0)
    total_bill = total_cost + (days * standing)
    return {"total_bill": round(total_bill, 2), "unit_cost": round(total_cost, 2)}
```

---

### Modification Task 4: "Add a New Anomaly Pattern: `afternoon_surge`"
**File to modify:** `src/explain.py`
In `explain_anomaly()`, before the `evening_peak` branch:
```python
elif hour in [13, 14, 15, 16] and multiplier >= 2.5:
    pattern_type = "afternoon_surge"
    explanation_text = f"Unusual afternoon energy surge: Usage surged to {actual_kwh:.2f} kWh ({multiplier:.1f}x normal) at {hour:02d}:00."
```
In `src/recommend.py` add to `RECOMMENDATION_CATALOG`:
```python
"afternoon_surge": [
    {
        "action": "Check solar air conditioning or heavy midday appliances.",
        "description": "Midday spikes often occur when cooling units cycle rapidly during peak temperature hours.",
        "kwh_fraction": 0.25,
    }
]
```

---

### Modification Task 5: "Change Forecast Horizon from 30 Days to 14 Days"
**In Streamlit UI (`app/app.py`):**
Simply drag the sidebar slider **Forecast horizon (days)** from 30 to 14, or in `app/app.py` change `st.sidebar.slider("Forecast horizon (days)", 7, 30, 30, 1)` to `(..., 7, 30, 14, 1)`.
The model immediately re-predicts for $14 \times 24 = 336$ hours and updates the bill projection table.
