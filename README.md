# WattWise AI: Intelligent Electricity Anomaly Detection & Bill Forecasting

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-1.67-FF4B4B.svg)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**WattWise AI** is an end-to-end Machine Learning software platform designed to ingest smart meter time series, detect abnormal energy consumption patterns using unsupervised learning, project future energy usage and electricity bills with quantified uncertainty, and deliver transparent energy-saving recommendations.

Developed strictly following **Path A: Software-Based Project** requirements with mandatory **Streamlit** front-end execution.

---

## ⚡ Key Capabilities

1. **Anomaly detection (`IsolationForest`)** on 5 past-only deviation features, compared with a rolling Z-score baseline.
2. **Direct 30-day forecasting (`RandomForestRegressor`)** from past usage and calendar features, with the 10th to 90th percentile of tree predictions as a spread.
3. **Rule-based explanations and recommendations** applied to the flagged hours.
4. **Streamlit dashboard** (dark theme, 8 tabs, interactive Plotly charts, live replay monitor) with household selection or CSV upload, input validation, adjustable settings and CSV downloads.

**Data:** real half-hourly readings from the Kaggle dataset *Smart meters in London* (jeanmidev), derived from the Low Carbon London trial by UK Power Networks. This project uses 50 households for 2013. Anomaly **labels** do not exist in the data, so test anomalies are injected.

---

## 🏗️ System Architecture

![System Pipeline Diagram](reports/figures/system_pipeline_diagram.png)

```text
wattwise/
├── app/
│   └── app.py                     # Streamlit web application
├── data/
│   ├── raw/                       # Real 2013 London smart meter subset, weather, holidays
│   ├── processed/                 # Cleaned hourly.parquet and daily.parquet datasets
│   └── sample_test_files/         # Representative & boundary test CSV fixtures
├── models/
│   ├── isolation_forest.joblib    # Serialized Isolation Forest model
│   └── rf_forecast.joblib         # Serialized Random Forest Forecaster model
├── notebooks/
│   ├── 01_eda.ipynb               # Ingestion, data-quality & diurnal profile analysis
│   ├── 02_anomaly.ipynb           # Isolation Forest training, tuning & Z-score benchmark
│   └── 03_forecast.ipynb          # Forecaster training, uncertainty & bill projections
├── reports/
│   ├── figures/                   # Evaluation plots and pipeline diagram (PNG)
│   ├── anomaly_metrics.csv        # Quantitative comparison table (IF vs Baseline)
│   ├── anomaly_type_breakdown.csv # Detailed recall by anomaly failure mode
│   ├── forecast_metrics.csv       # Quantitative comparison table (RF vs Naive)
│   ├── WattWise_AI_Report.md      # Comprehensive academic project report
│   └── WattWise_AI_Slides.md      # Presentation slide deck outline
├── src/
│   ├── __init__.py
│   ├── preprocess.py              # Ingestion, cleaning, gap interpolation & resampling
│   ├── features.py                # Temporal, rolling, lag & profile ratio engineering
│   ├── anomaly.py                 # Isolation Forest, Z-score baseline & synthetic injection
│   ├── forecast.py                # Random Forest multi-step forecaster & naive baseline
│   ├── bill.py                    # Tariff models, bill estimation & avoidable costs
│   ├── explain.py                 # Multiplier calculation & plain-English explanation
│   ├── recommend.py               # Pattern-to-action recommendation catalog
│   └── evaluate.py                # Consolidated evaluation runner
├── tests/
│   ├── test_explain_recommend.py  # Unit tests for explanation and recommendation rules
│   └── test_pipeline.py           # End-to-end integration tests (clean, feat, models, app)
├── requirements.txt               # Pinned package dependencies
├── LICENSE                        # MIT License
└── README.md                      # Project documentation and setup guide
```

---

## 📊 Dataset

**Data:** real half-hourly readings from the Kaggle dataset *Smart meters in London* (jeanmidev), derived from the Low Carbon London trial by UK Power Networks. This project uses 50 households for 2013. Anomaly **labels** do not exist in the data, so test anomalies are injected.

Source: https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london

The 2013 subset is included. To rebuild it, put `halfhourly_dataset.zip` and `weather_hourly_darksky.csv.zip` in `data/raw/kaggle/`, then run:

```bash
python -m src.prepare_real_data
python -m src.run_pipeline
```

---

## 🚀 Setup & Installation

### 1. Prerequisites
- Python 3.11 or 3.12 installed.

### 2. Environment Setup
```bash
# Create virtual environment
python -m venv .venv

# Activate environment (Windows PowerShell)
.venv\Scripts\Activate.ps1

# Install pinned dependencies
pip install -r requirements.txt
```

---

## 🖥️ Running the Streamlit Application

Launch the interactive web platform:

```bash
streamlit run app/app.py
```

Open `http://localhost:8501` in your browser.
1. Select a household (e.g. `MAC000002`) from the sidebar or upload a CSV file.
2. Adjust your tariff (default: £0.28/kWh unit rate + £0.60/day standing charge).
3. Click **🚀 Run Full Analysis**.
4. Explore the eight tabs: Overview, Live Monitor (hour-by-hour replay with alerts), Anomalies, Forecast & Bill, Actions, Usage Explorer, Model Performance and About.

---

## 🧪 Running Unit & Integration Tests

Execute the comprehensive test suite covering all pipeline stages:

```bash
pytest tests/ -v
```

---

## 📈 Evaluation Summary

### Anomaly detection (last 3 months, 3,285 injected anomalies)

| Model | Precision | Recall | F1-Score | True Positives | False Positives | False Negatives |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Isolation Forest (WattWise) | **0.7833** | **0.7747** | **0.7790** | 2,545 | 704 | 740 |
| Rolling Z-Score Baseline | 0.4221 | 0.4463 | 0.4339 | 1,466 | 2,007 | 1,819 |

| Anomaly Type | Injected | Isolation Forest Recall | Z-Score Recall |
| :--- | :---: | :---: | :---: |
| Spike | 1,095 | 95.9% | 89.2% |
| High overnight usage | 1,095 | 53.9% | 39.4% |
| Sudden daytime drop | 1,095 | 82.7% | 5.2% |

Features, sample size and contamination were tuned on July to September (`python -m src.tune_anomaly`); test F1 rose from 0.62 to 0.78.

### Is the training data enough?

A learning curve (`python -m src.learning_curve`) retrains both models on 10, 20, 35 and 50 households: anomaly F1 goes 0.674, 0.771, 0.776, 0.779 and forecast MAE 0.416, 0.415, 0.400, 0.401 kWh. The scores level off, so more data would add little. Training both models takes about 24 seconds on a laptop CPU; no GPU or Colab is needed.

### 30-day forecast (December 2013, 50 households)

| Model | MAE (kWh) | RMSE (kWh) | WAPE | Mean 30-day energy cost error |
| :--- | :---: | :---: | :---: | :---: |
| Random Forest | **0.4009** | **0.7286** | **43.6%** | **£24.30** |
| Repeat last week | 0.4938 | 0.9270 | 53.7% | £26.72 |
| 4-week median | 0.4189 | 0.7892 | 45.6% | £30.61 |

---

## ⚠️ Known Limitations

- 50 London households for one year.
- No real fault labels; anomaly scores rely on injected anomalies.
- High overnight usage is found only 54% of the time.
- Hourly forecast error is still high.
- The first 7 days of a series are not flagged.
- Explanations and savings figures are rule-based estimates.
