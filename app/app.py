"""
WattWise AI - Streamlit Web Application
Smart meter anomaly detection, bill forecasting and energy-saving actions.

Run from the project folder:  python -m streamlit run app/app.py
"""

from pathlib import Path
import sys

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(APP_DIR))

import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.anomaly import score, train_isolation_forest
from src.bill import estimate_avoidable_cost, estimate_bill
from src.explain import explain_anomaly
from src.features import WARMUP_HOURS, build_features
from src.forecast import make_forecast_features, predict, train_rf
from src.preprocess import prepare_upload
from src.recommend import recommend
from theme import C, PATTERN_COLORS, PATTERN_LABELS, inject_css, kpi, section, style_fig

st.set_page_config(
    page_title="WattWise AI - Smart Meter Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


# ---------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_models():
    """Load the pre-trained Isolation Forest and Random Forest models."""
    if_path = ROOT / "models/isolation_forest.joblib"
    rf_path = ROOT / "models/rf_forecast.joblib"
    if_model = joblib.load(if_path) if if_path.exists() else None
    rf_model = joblib.load(rf_path) if rf_path.exists() else None
    return if_model, rf_model


@st.cache_data(show_spinner=False)
def load_reference_dataset() -> pd.DataFrame:
    """Processed hourly London smart meter data (50 households, 2013)."""
    path = ROOT / "data/processed/hourly.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_csv(relative: str):
    path = ROOT / relative
    return pd.read_csv(path) if path.exists() else None


@st.cache_data(show_spinner=False)
def run_analysis(active_df: pd.DataFrame, contamination: float, tariff: float,
                 standing: float, horizon: int) -> dict:
    """Full ML pipeline for one household: features, anomalies, explanations, forecast, bill."""
    timespan_days = (active_df["timestamp"].max() - active_df["timestamp"].min()).total_seconds() / 86400.0
    featured = build_features(active_df)

    if_model, rf_model = load_models()
    if if_model is None or abs(if_model.contamination - contamination) > 1e-6:
        # A different sensitivity needs a refit on this household's data
        if_model = train_isolation_forest(featured, contamination=contamination, save_path=None)
    scored = score(if_model, featured)

    profile = featured.groupby(["dayofweek", "hour"])["profile_median"].mean().reset_index()
    anomalies = scored[scored["anomaly_flag"]].copy()

    explanations, excess_by_pattern = [], {}
    for _, row in anomalies.iterrows():
        exp = explain_anomaly(row, household_profile=profile)
        exp["anomaly_score"] = float(row["anomaly_score"])
        explanations.append(exp)
        excess = max(0.0, exp["actual_kwh"] - exp["normal_kwh"])
        excess_by_pattern[exp["pattern_type"]] = excess_by_pattern.get(exp["pattern_type"], 0.0) + excess

    recommendations = []
    for pattern, total_excess in excess_by_pattern.items():
        # Scale each pattern's total excess to a 30-day month
        recommendations.extend(recommend(pattern, magnitude=total_excess * 30.0 / timespan_days,
                                         tariff_per_kwh=tariff, events_per_month=1.0))

    if rf_model is None:
        rf_model = train_rf(make_forecast_features(active_df), save_path=None)
    forecast = predict(rf_model, history=active_df, horizon_days=horizon)

    bill = estimate_bill(kwh_series=forecast, tariff_per_kwh=tariff,
                         standing_charge_per_day=standing, n_days=horizon)
    report = pd.DataFrame(explanations)
    avoidable = estimate_avoidable_cost(
        anomalies["kwh"].sum() if not anomalies.empty else 0.0,
        report["normal_kwh"].sum() if not report.empty else 0.0,
        tariff,
    )
    return {
        "scored": scored, "anomalies": anomalies, "report": report,
        "recommendations": recommendations, "forecast": forecast, "bill": bill,
        "avoidable": avoidable, "timespan_days": timespan_days,
    }


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
st.sidebar.markdown(
    f"""
    <div style="display:flex;align-items:center;gap:.7rem;margin-bottom:.4rem">
      <div style="font-size:2.1rem;line-height:1">⚡</div>
      <div>
        <div style="font-weight:800;font-size:1.35rem;color:{C['text']}">WattWise AI</div>
        <div style="color:{C['muted']};font-size:.8rem">Smart meter intelligence</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown("##### 📂 Data")
data_source = st.sidebar.radio(
    "Data source", ["London household (dataset)", "Upload meter CSV"], index=0,
    label_visibility="collapsed",
)

df_ref = load_reference_dataset()
selected_df = pd.DataFrame()
source_label = ""

if data_source == "London household (dataset)":
    if not df_ref.empty:
        households = sorted(df_ref["household_id"].unique().tolist())
        selected_household = st.sidebar.selectbox("Household ID", households, index=0)
        selected_df = df_ref[df_ref["household_id"] == selected_household].copy()
        source_label = selected_household
    else:
        st.sidebar.warning("No processed dataset found. Run the pipeline or upload a CSV.")
else:
    for label, name in [("📥 Sample: normal 30 days", "representative_valid_household_30d.csv"),
                        ("📥 Sample: with injected faults", "representative_anomalous_household.csv")]:
        path = ROOT / "data/sample_test_files" / name
        if path.exists():
            st.sidebar.download_button(label, data=path.read_bytes(), file_name=name,
                                       mime="text/csv", width="stretch")
    uploaded = st.sidebar.file_uploader("Upload smart meter CSV", type=["csv", "parquet"])
    if uploaded is not None:
        try:
            raw = pd.read_parquet(uploaded) if uploaded.name.endswith(".parquet") else pd.read_csv(uploaded)
            selected_df = prepare_upload(raw)
            source_label = uploaded.name
            st.sidebar.success(f"Loaded {len(selected_df):,} hourly readings")
        except Exception as exc:
            st.sidebar.error(f"Could not read the file: {exc}")

date_range = None
if not selected_df.empty:
    selected_df["timestamp"] = pd.to_datetime(selected_df["timestamp"])
    min_date, max_date = selected_df["timestamp"].min().date(), selected_df["timestamp"].max().date()
    date_range = st.sidebar.date_input("Analysis period", value=(min_date, max_date),
                                       min_value=min_date, max_value=max_date)

st.sidebar.markdown("##### 💷 Tariff")
tariff_per_kwh = st.sidebar.number_input("Unit rate (£/kWh)", 0.05, 1.50, 0.28, 0.01,
                                         help="Illustrative default; enter your own tariff.")
standing_charge_per_day = st.sidebar.number_input("Standing charge (£/day)", 0.00, 3.00, 0.60, 0.05)

st.sidebar.markdown("##### 🧠 Model settings")
contamination = st.sidebar.slider(
    "Anomaly sensitivity (contamination)", 0.001, 0.05, 0.01, 0.001, format="%.3f",
    help="Share of hours treated as unusual. 0.01 was chosen on validation data; "
         "any other value refits the Isolation Forest on this household.",
)
forecast_horizon = st.sidebar.slider("Forecast horizon (days)", 7, 30, 30, 1)

run_button = st.sidebar.button("🚀 Run Full Analysis", type="primary", width="stretch")
if run_button:
    st.session_state["analysis_performed"] = True

# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    period_text = f"{date_range[0]:%d %b %Y} → {date_range[1]:%d %b %Y}"
else:
    period_text = "select a full period"
if_model_loaded, rf_model_loaded = load_models()
model_text = "Pre-trained" if if_model_loaded is not None and rf_model_loaded is not None else "Train on demand"

st.markdown(
    f"""
    <div class="hero">
      <div style="display:flex;align-items:center"><span class="hero-bolt">⚡</span><span class="hero-title">WattWise AI · Smart Energy Intelligence</span></div>
      <div class="hero-sub">Detects unusual electricity use, explains it, forecasts the next bill
      and suggests what to check, using Isolation Forest and Random Forest models trained on real
      London smart meter data.</div>
      <span class="chip">📍 Source: <b>{source_label or "none selected"}</b></span>
      <span class="chip">🗓️ Period: <b>{period_text}</b></span>
      <span class="chip">🤖 Models: <b>{model_text}</b></span>
      <span class="chip">💷 Tariff: <b>£{tariff_per_kwh:.2f}/kWh</b></span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# Welcome screen (before the first run)
# ---------------------------------------------------------
if "analysis_performed" not in st.session_state:
    cols = st.columns(4)
    features = [
        ("🚨", "Anomaly detection", "An Isolation Forest flags hours that do not fit the household's own pattern."),
        ("🗣️", "Plain-English reasons", "Each flag is compared with the usual level for that weekday and hour."),
        ("🔮", "30-day forecast", "A Random Forest predicts every hour ahead and turns it into a bill range."),
        ("💡", "Actions", "Detected patterns map to practical checks with estimated savings."),
    ]
    for col, (icon, title, text) in zip(cols, features):
        col.markdown(f'<div class="panel"><div class="feature-icon">{icon}</div>'
                     f'<div class="feature-title">{title}</div><div class="feature-text">{text}</div></div>',
                     unsafe_allow_html=True)

    if not selected_df.empty:
        section("Data preview", "Daily consumption of the selected data. Click 🚀 Run Full Analysis in the sidebar to start.")
        daily = selected_df.set_index("timestamp")["kwh"].resample("D").sum().reset_index()
        fig = go.Figure(go.Scatter(x=daily["timestamp"], y=daily["kwh"], mode="lines", fill="tozeroy",
                                   line=dict(color=C["cyan"], width=2), fillcolor=rgba(C["cyan"], 0.15),
                                   name="Daily kWh"))
        st.plotly_chart(style_fig(fig, 300, legend=False).update_yaxes(title="kWh per day"), width="stretch")
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Hourly readings", f"{len(selected_df):,}")
        p2.metric("Days covered", f"{(selected_df['timestamp'].max() - selected_df['timestamp'].min()).days + 1}")
        p3.metric("Mean per day", f"{daily['kwh'].mean():.2f} kWh")
        p4.metric("Highest hour", f"{selected_df['kwh'].max():.2f} kWh")
    else:
        st.info("👈 Choose a London household or upload a smart meter CSV in the sidebar, "
                "then click **🚀 Run Full Analysis**.")
    st.markdown('<div class="footer">WattWise AI · AI2002 Semester Project · Data: Smart Meters in London (Low Carbon London trial, 2013)</div>',
                unsafe_allow_html=True)
    st.stop()

# ---------------------------------------------------------
# Validation
# ---------------------------------------------------------
if selected_df.empty:
    st.error("❌ No smart meter data available. Select a household or upload a valid CSV.")
    st.stop()

if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_ts = pd.to_datetime(date_range[0])
    end_ts = pd.to_datetime(date_range[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    active_df = selected_df[(selected_df["timestamp"] >= start_ts) & (selected_df["timestamp"] <= end_ts)].copy()
else:
    st.warning("Select both a start and an end date for the analysis period.")
    st.stop()

if active_df.empty:
    st.error("❌ No readings in the selected period.")
    st.stop()

timespan_days = (active_df["timestamp"].max() - active_df["timestamp"].min()).total_seconds() / 86400.0
if timespan_days < 14:
    st.error(f"❌ The selected period covers only {timespan_days:.1f} days. WattWise AI needs at least "
             "14 days to learn daily and weekly patterns.")
    st.stop()

with st.spinner("Running feature engineering, anomaly detection and forecasting..."):
    res = run_analysis(active_df.reset_index(drop=True), contamination, tariff_per_kwh,
                       standing_charge_per_day, forecast_horizon)

scored, anomalies, report = res["scored"], res["anomalies"], res["report"]
forecast, bill, avoidable = res["forecast"], res["bill"], res["avoidable"]
recommendations = res["recommendations"]

daily = active_df.set_index("timestamp")["kwh"].resample("D").sum()
daily = daily[daily.index.isin(active_df["timestamp"].dt.normalize().unique())]
anom_per_day = anomalies.groupby(anomalies["timestamp"].dt.normalize()).size() if not anomalies.empty else pd.Series(dtype=int)
avg_daily = active_df["kwh"].sum() / max(timespan_days, 1e-9)
hourly_mean = active_df.groupby(active_df["timestamp"].dt.hour)["kwh"].mean()
peak_hour = int(hourly_mean.idxmax())

# Data for the live monitor (read by the auto-refreshing fragment)
live_key = (source_label, str(active_df["timestamp"].min()), str(active_df["timestamp"].max()), contamination)
st.session_state["live_data"] = scored[["timestamp", "kwh", "profile_median", "anomaly_score",
                                        "anomaly_flag", "history_hours"]].reset_index(drop=True)
st.session_state["live_expl"] = (
    {str(pd.Timestamp(r.timestamp)): (r.pattern_type, r.explanation_text) for r in report.itertuples()}
    if not report.empty else {}
)
st.session_state["live_tariff"] = tariff_per_kwh
first_scored = int(np.argmax(st.session_state["live_data"]["history_hours"].to_numpy() >= WARMUP_HOURS))
if st.session_state.get("live_key") != live_key:
    st.session_state.update(live_key=live_key, live_idx=first_scored, live_start=first_scored, live_running=False)

tabs = st.tabs([
    "🏠 Overview", "📡 Live Monitor", "🚨 Anomalies", "🔮 Forecast & Bill",
    "💡 Actions", "🔬 Usage Explorer", "🧠 Model Performance", "ℹ️ About",
])

# =========================================================
# TAB 1: Overview
# =========================================================
with tabs[0]:
    n_anom = len(anomalies)
    pct_anom = n_anom / max(len(scored), 1) * 100
    k = st.columns(5)
    k[0].markdown(kpi(f"Predicted {forecast_horizon}-day bill", f"£{bill['total_bill']:.2f}",
                      f"Range £{bill['lower_bill']:.2f} – £{bill['upper_bill']:.2f}", C["cyan"]), unsafe_allow_html=True)
    k[1].markdown(kpi("Anomalies detected", f"{n_anom}", f"{pct_anom:.2f}% of hours flagged",
                      C["red"] if n_anom else C["green"]), unsafe_allow_html=True)
    k[2].markdown(kpi("Avoidable cost", f"£{avoidable['avoidable_cost_gbp']:.2f}",
                      f"{avoidable['excess_kwh']:.1f} kWh above usual", C["amber"]), unsafe_allow_html=True)
    k[3].markdown(kpi("Average use", f"{avg_daily:.2f}", f"£{avg_daily * tariff_per_kwh + standing_charge_per_day:.2f} per day",
                      C["blue"], unit="kWh/day"), unsafe_allow_html=True)
    k[4].markdown(kpi("Typical peak hour", f"{peak_hour:02d}:00", f"{hourly_mean.max():.2f} kWh on average",
                      C["violet"]), unsafe_allow_html=True)

    left, right = st.columns([2, 1])
    with left:
        section("Daily consumption", "Days with at least one flagged hour are shown in red.")
        colors = [C["red"] if anom_per_day.get(d, 0) > 0 else C["blue"] for d in daily.index]
        fig = go.Figure()
        fig.add_bar(x=daily.index, y=daily.values, marker_color=colors, name="Daily kWh",
                    customdata=[anom_per_day.get(d, 0) for d in daily.index],
                    hovertemplate="%{x|%a %d %b}<br>%{y:.2f} kWh<br>%{customdata} flagged hours<extra></extra>")
        fig.add_scatter(x=daily.index, y=daily.rolling(7, min_periods=1).mean(), mode="lines",
                        line=dict(color=C["cyan"], width=2.5), name="7-day average")
        st.plotly_chart(style_fig(fig, 360).update_yaxes(title="kWh per day"), width="stretch")
    with right:
        section("Recent usage level", "Last 7 days compared with the period average.")
        last7, overall = daily.tail(7).mean(), daily.mean()
        top = max(overall * 2, last7 * 1.2)
        gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta", value=last7,
            number=dict(suffix=" kWh/day", font=dict(size=30, color=C["text"]), valueformat=".1f"),
            delta=dict(reference=overall, relative=True, valueformat=".0%",
                       increasing=dict(color=C["red"]), decreasing=dict(color=C["green"])),
            gauge=dict(
                axis=dict(range=[0, top], tickcolor=C["muted"]),
                bar=dict(color=C["cyan"], thickness=0.3),
                bgcolor="rgba(0,0,0,0)", borderwidth=0,
                steps=[dict(range=[0, overall * 0.9], color=rgba(C["green"], 0.18)),
                       dict(range=[overall * 0.9, overall * 1.2], color=rgba(C["amber"], 0.18)),
                       dict(range=[overall * 1.2, top], color=rgba(C["red"], 0.18))],
                threshold=dict(line=dict(color=C["text"], width=3), thickness=0.8, value=overall),
            ),
        ))
        st.plotly_chart(style_fig(gauge, 250, legend=False).update_layout(margin=dict(t=30, b=0)), width="stretch")

        if not report.empty:
            counts = report["pattern_type"].value_counts()
            donut = go.Figure(go.Pie(
                labels=[PATTERN_LABELS.get(p, p) for p in counts.index], values=counts.values, hole=0.62,
                marker=dict(colors=[PATTERN_COLORS.get(p, C["muted"]) for p in counts.index],
                            line=dict(color=C["bg"], width=2)),
                textinfo="value", sort=False,
            ))
            donut.update_layout(annotations=[dict(text=f"<b>{n_anom}</b><br>flags", showarrow=False,
                                                  font=dict(size=16, color=C["text"]))])
            st.plotly_chart(style_fig(donut, 230).update_layout(
                legend=dict(orientation="v", x=1.0, y=0.5, xanchor="left", yanchor="middle"),
                margin=dict(t=10, b=10)), width="stretch")

    a, b = st.columns([1, 1])
    with a:
        section("Latest alerts")
        if report.empty:
            st.success("✅ No unusual hours in this period.")
        else:
            for r in report.sort_values("timestamp", ascending=False).head(5).itertuples():
                color = PATTERN_COLORS.get(r.pattern_type, C["muted"])
                st.markdown(
                    f'<div class="alert" style="--accent:{color}"><div class="alert-time">'
                    f'<span class="tag">{PATTERN_LABELS.get(r.pattern_type, r.pattern_type)}</span>'
                    f'{pd.Timestamp(r.timestamp):%a %d %b %Y, %H:%M} · {r.actual_kwh:.2f} kWh (usual {r.normal_kwh:.2f})</div>'
                    f'<div class="alert-text">{r.explanation_text}</div></div>',
                    unsafe_allow_html=True)
    with b:
        section(f"Next {forecast_horizon} days at a glance")
        fc_daily = forecast.set_index("timestamp")["predicted_kwh"].resample("D").sum()
        fig = go.Figure(go.Bar(x=fc_daily.index, y=fc_daily.values, name="Forecast kWh",
                               marker=dict(color=fc_daily.values, colorscale=[[0, C["blue"]], [1, C["violet"]]]),
                               hovertemplate="%{x|%a %d %b}<br>%{y:.2f} kWh<extra></extra>"))
        st.plotly_chart(style_fig(fig, 300, legend=False).update_yaxes(title="kWh per day"), width="stretch")

# =========================================================
# TAB 2: Live Monitor (replays recorded readings hour by hour)
# =========================================================
SPEEDS = {"1 hour per tick": 1, "3 hours per tick": 3, "6 hours per tick": 6, "1 day per tick": 24}


def _toggle_live():
    data = st.session_state["live_data"]
    if not st.session_state["live_running"] and st.session_state["live_idx"] >= len(data) - 1:
        st.session_state["live_idx"] = st.session_state["live_start"] = first_scored
    st.session_state["live_running"] = not st.session_state["live_running"]


def _restart_live():
    st.session_state["live_idx"] = st.session_state["live_start"] = first_scored


def _jump_to_next():
    data = st.session_state["live_data"]
    ahead = np.flatnonzero(data["anomaly_flag"].to_numpy()[st.session_state["live_idx"] + 1:])
    if ahead.size:
        target = st.session_state["live_idx"] + 1 + int(ahead[0])
        st.session_state["live_idx"] = max(first_scored, target - 12)
        st.session_state["live_start"] = st.session_state["live_idx"]


def render_live():
    data = st.session_state["live_data"]
    n = len(data)
    if st.session_state["live_running"]:
        step = SPEEDS.get(st.session_state.get("live_speed", "1 hour per tick"), 1)
        st.session_state["live_idx"] = min(st.session_state["live_idx"] + step, n - 1)
        if st.session_state["live_idx"] >= n - 1:
            st.session_state["live_running"] = False
    i = st.session_state["live_idx"]
    row = data.iloc[i]
    usual = float(row["profile_median"])
    running = st.session_state["live_running"]

    status = ('<span class="live-dot"></span><b style="color:#34D399">STREAMING</b>' if running
              else '<span class="live-dot paused"></span><b style="color:#94A3B8">PAUSED</b>')
    alert = (f'&nbsp;&nbsp;<span class="tag" style="--accent:{C["red"]}">ANOMALY</span>'
             if row["anomaly_flag"] else "")
    st.markdown(f'<div class="panel" style="padding:.6rem 1rem">{status}&nbsp;&nbsp;'
                f'<span style="color:{C["text"]};font-weight:650">{pd.Timestamp(row["timestamp"]):%A %d %B %Y · %H:00}</span>'
                f'{alert}</div>', unsafe_allow_html=True)

    start = st.session_state.get("live_start", 0)
    cost = float(data["kwh"].iloc[start:i + 1].sum()) * st.session_state["live_tariff"]
    flagged_so_far = int(data["anomaly_flag"].iloc[start:i + 1].sum())
    m = st.columns(4)
    m[0].metric("Current reading", f"{row['kwh']:.2f} kWh", f"{row['kwh'] - usual:+.2f} vs usual", delta_color="inverse")
    m[1].metric("Usual for this hour", f"{usual:.2f} kWh")
    m[2].metric("Anomaly score", f"{row['anomaly_score']:.2f}", "flagged" if row["anomaly_flag"] else "normal",
                delta_color="inverse" if row["anomaly_flag"] else "off")
    m[3].metric("Energy cost since start", f"£{cost:.2f}", f"{flagged_so_far} alerts", delta_color="off")

    g, chart = st.columns([1, 2.2])
    with g:
        top = max(float(data["kwh"].quantile(0.995)), float(row["kwh"]) * 1.1, usual * 3, 0.5)
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=float(row["kwh"]),
            number=dict(suffix=" kWh", font=dict(size=34, color=C["red"] if row["anomaly_flag"] else C["text"]),
                        valueformat=".2f"),
            title=dict(text="Live meter", font=dict(color=C["muted"], size=14)),
            gauge=dict(
                axis=dict(range=[0, top], tickcolor=C["muted"]),
                bar=dict(color=C["red"] if row["anomaly_flag"] else C["cyan"], thickness=0.35),
                bgcolor="rgba(0,0,0,0)", borderwidth=0,
                steps=[dict(range=[0, min(usual * 1.5, top)], color=rgba(C["green"], 0.16)),
                       dict(range=[min(usual * 1.5, top), min(usual * 3, top)], color=rgba(C["amber"], 0.16)),
                       dict(range=[min(usual * 3, top), top], color=rgba(C["red"], 0.16))],
                threshold=dict(line=dict(color=C["text"], width=3), thickness=0.85, value=usual),
            ),
        ))
        st.plotly_chart(style_fig(gauge, 300, legend=False).update_layout(margin=dict(t=50, b=0)),
                        width="stretch", key="live_gauge")
    with chart:
        win = data.iloc[max(0, i - 71): i + 1]
        flags = win[win["anomaly_flag"]]
        fig = go.Figure()
        fig.add_scatter(x=win["timestamp"], y=win["profile_median"], mode="lines", name="Usual level",
                        line=dict(color=C["muted"], dash="dot", width=1.5))
        fig.add_scatter(x=win["timestamp"], y=win["kwh"], mode="lines", name="Reading", fill="tozeroy",
                        line=dict(color=C["cyan"], width=2.2, shape="spline", smoothing=0.6),
                        fillcolor=rgba(C["cyan"], 0.12))
        fig.add_scatter(x=flags["timestamp"], y=flags["kwh"], mode="markers", name="Anomaly",
                        marker=dict(color=C["red"], size=12, line=dict(color="white", width=1.5)))
        fig.add_scatter(x=[row["timestamp"]], y=[row["kwh"]], mode="markers", name="Now", showlegend=False,
                        marker=dict(color=C["red"] if row["anomaly_flag"] else C["green"], size=16, symbol="circle",
                                    line=dict(color="white", width=2)))
        fig.update_layout(title=dict(text="Last 72 hours", font=dict(size=14, color=C["muted"])))
        st.plotly_chart(style_fig(fig, 300).update_yaxes(title="kWh"), width="stretch", key="live_chart")

    st.progress(i / max(n - 1, 1), text=f"Replay position: hour {i + 1:,} of {n:,}")

    section("Alert feed")
    expl = st.session_state["live_expl"]
    hits = data.iloc[start:i + 1]
    hits = hits[hits["anomaly_flag"]].tail(5).iloc[::-1]
    if hits.empty:
        st.caption("No alerts yet in this replay.")
    for r in hits.itertuples():
        pattern, text = expl.get(str(pd.Timestamp(r.timestamp)), ("unclassified", "Unusual reading."))
        color = PATTERN_COLORS.get(pattern, C["muted"])
        st.markdown(f'<div class="alert" style="--accent:{color}"><div class="alert-time">'
                    f'<span class="tag">{PATTERN_LABELS.get(pattern, pattern)}</span>'
                    f'{pd.Timestamp(r.timestamp):%a %d %b, %H:%M} · {r.kwh:.2f} kWh · score {r.anomaly_score:.2f}</div>'
                    f'<div class="alert-text">{text}</div></div>', unsafe_allow_html=True)


with tabs[1]:
    section("Live meter replay",
            "Replays this household's recorded readings hour by hour, as a smart meter would send them. "
            "Each hour is scored by the trained Isolation Forest. This is a replay, not a live meter connection.")
    c1, c2, c3, c4 = st.columns([1, 1, 1.3, 1.6])
    c1.button("⏸ Pause" if st.session_state["live_running"] else "▶ Start", on_click=_toggle_live,
              type="primary", width="stretch")
    c2.button("↺ Restart", on_click=_restart_live, width="stretch")
    c3.button("⏭ Jump to next anomaly", on_click=_jump_to_next, width="stretch")
    c4.selectbox("Speed", list(SPEEDS), key="live_speed", label_visibility="collapsed")
    st.fragment(run_every=1.0 if st.session_state["live_running"] else None)(render_live)()

# =========================================================
# TAB 3: Anomalies
# =========================================================
with tabs[2]:
    section("Consumption timeline and anomaly score",
            "Markers are coloured by pattern. A score above 0.5 means the hour is flagged. "
            "The first 7 days are used to learn the usual pattern and are never flagged.")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.06)
    fig.add_scatter(x=scored["timestamp"], y=scored["kwh"], mode="lines", name="Hourly kWh",
                    line=dict(color=C["blue"], width=1.2), row=1, col=1)
    if not report.empty:
        rep = report.assign(ts=pd.to_datetime(report["timestamp"]))
        for pattern, grp in rep.groupby("pattern_type"):
            fig.add_scatter(x=grp["ts"], y=grp["actual_kwh"], mode="markers", name=PATTERN_LABELS.get(pattern, pattern),
                            marker=dict(color=PATTERN_COLORS.get(pattern, C["muted"]), size=10,
                                        line=dict(color="white", width=1)),
                            customdata=np.stack([grp["normal_kwh"], grp["anomaly_score"]], axis=1),
                            hovertemplate="%{x|%a %d %b %H:%M}<br>%{y:.2f} kWh (usual %{customdata[0]:.2f})"
                                          "<br>score %{customdata[1]:.2f}<extra></extra>",
                            row=1, col=1)
    fig.add_scatter(x=scored["timestamp"], y=scored["anomaly_score"], mode="lines", name="Anomaly score",
                    line=dict(color=C["violet"], width=1), fill="tozeroy", fillcolor=rgba(C["violet"], 0.15),
                    row=2, col=1)
    fig.add_hline(y=0.5, line=dict(color=C["red"], dash="dash", width=1), row=2, col=1)
    fig.update_xaxes(rangeselector=dict(
        buttons=[dict(count=7, label="7d", step="day", stepmode="backward"),
                 dict(count=1, label="1m", step="month", stepmode="backward"),
                 dict(count=3, label="3m", step="month", stepmode="backward"),
                 dict(step="all", label="All")],
        bgcolor=C["card2"], activecolor=C["border"], font=dict(color=C["text"])), row=1, col=1)
    style_fig(fig, 560)
    fig.update_yaxes(title="kWh", row=1, col=1)
    fig.update_yaxes(title="Score", range=[0, 1], row=2, col=1)
    st.plotly_chart(fig, width="stretch")

    if report.empty:
        st.success("✅ No unusual hours detected in this period.")
    else:
        h1, h2 = st.columns(2)
        with h1:
            section("When do anomalies happen?")
            by_hour = pd.to_datetime(report["timestamp"]).dt.hour.value_counts().reindex(range(24), fill_value=0)
            fig = go.Figure(go.Bar(x=[f"{h:02d}" for h in by_hour.index], y=by_hour.values,
                                   marker=dict(color=by_hour.values, colorscale=[[0, C["blue"]], [1, C["red"]]])))
            st.plotly_chart(style_fig(fig, 300, legend=False).update_xaxes(title="Hour of day")
                            .update_yaxes(title="Flagged hours"), width="stretch")
        with h2:
            section("Pattern breakdown")
            counts = report["pattern_type"].value_counts().sort_values()
            fig = go.Figure(go.Bar(y=[PATTERN_LABELS.get(p, p) for p in counts.index], x=counts.values,
                                   orientation="h", marker_color=[PATTERN_COLORS.get(p, C["muted"]) for p in counts.index],
                                   text=counts.values, textposition="outside"))
            st.plotly_chart(style_fig(fig, 300, legend=False).update_xaxes(title="Flagged hours"), width="stretch")

        section("Anomaly diagnostics", "Every flagged hour with the usual level and a plain-English reason.")
        table = report.assign(
            timestamp=pd.to_datetime(report["timestamp"]),
            pattern_type=report["pattern_type"].map(lambda p: PATTERN_LABELS.get(p, p)),
        )[["timestamp", "actual_kwh", "normal_kwh", "multiplier_vs_normal", "anomaly_score",
           "pattern_type", "explanation_text"]].sort_values("anomaly_score", ascending=False)
        st.dataframe(
            table, hide_index=True, width="stretch", height=380,
            column_config={
                "timestamp": st.column_config.DatetimeColumn("Time", format="ddd D MMM YYYY, HH:mm"),
                "actual_kwh": st.column_config.NumberColumn("Measured", format="%.2f kWh"),
                "normal_kwh": st.column_config.NumberColumn("Usual", format="%.2f kWh"),
                "multiplier_vs_normal": st.column_config.NumberColumn("× usual", format="%.1fx"),
                "anomaly_score": st.column_config.ProgressColumn("Score", min_value=0.0, max_value=1.0, format="%.2f"),
                "pattern_type": "Pattern",
                "explanation_text": st.column_config.TextColumn("Explanation", width="large"),
            },
        )
        st.download_button("⬇️ Download anomalies (CSV)", table.to_csv(index=False).encode(),
                           file_name="wattwise_anomalies.csv", mime="text/csv")

# =========================================================
# TAB 4: Forecast & Bill
# =========================================================
with tabs[3]:
    k = st.columns(4)
    k[0].markdown(kpi("Forecast energy", f"{bill['total_kwh']:.0f}", f"next {forecast_horizon} days",
                      C["cyan"], unit="kWh"), unsafe_allow_html=True)
    k[1].markdown(kpi("Estimated bill", f"£{bill['total_bill']:.2f}", "energy + standing charge", C["green"]),
                  unsafe_allow_html=True)
    k[2].markdown(kpi("Bill range", f"£{bill['lower_bill']:.0f} – £{bill['upper_bill']:.0f}",
                      "10th to 90th percentile of trees", C["violet"]), unsafe_allow_html=True)
    k[3].markdown(kpi("Average per day", f"£{bill['total_bill'] / forecast_horizon:.2f}",
                      f"{bill['total_kwh'] / forecast_horizon:.2f} kWh per day", C["amber"]), unsafe_allow_html=True)

    section(f"Hourly forecast for the next {forecast_horizon} days",
            "Grey: last 7 days of real readings. Shaded band: spread of the individual trees (not a calibrated interval).")
    recent = active_df.tail(7 * 24)
    fig = go.Figure()
    fig.add_scatter(x=recent["timestamp"], y=recent["kwh"], mode="lines", name="Recent history",
                    line=dict(color=C["muted"], width=1.4))
    fig.add_scatter(x=forecast["timestamp"], y=forecast["upper_bound"], mode="lines", line=dict(width=0),
                    showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=forecast["timestamp"], y=forecast["lower_bound"], mode="lines", line=dict(width=0),
                    fill="tonexty", fillcolor=rgba(C["green"], 0.18), name="Tree spread (10th–90th)")
    fig.add_scatter(x=forecast["timestamp"], y=forecast["predicted_kwh"], mode="lines", name="Random Forest forecast",
                    line=dict(color=C["green"], width=2))
    now = active_df["timestamp"].max()
    fig.add_shape(type="line", x0=now, x1=now, y0=0, y1=1, yref="paper", line=dict(color=C["amber"], dash="dash"))
    fig.add_annotation(x=now, y=1, yref="paper", text="forecast starts", showarrow=False,
                       font=dict(color=C["amber"]), xanchor="left", yanchor="bottom")
    st.plotly_chart(style_fig(fig, 420).update_yaxes(title="kWh per hour"), width="stretch")

    d1, d2 = st.columns(2)
    fc = forecast.set_index("timestamp")
    fc_day = fc.resample("D").sum()
    with d1:
        section("Daily forecast")
        fig = go.Figure(go.Bar(
            x=fc_day.index, y=fc_day["predicted_kwh"], marker_color=C["blue"], name="Forecast",
            error_y=dict(type="data", symmetric=False, color=C["muted"],
                         array=fc_day["upper_bound"] - fc_day["predicted_kwh"],
                         arrayminus=fc_day["predicted_kwh"] - fc_day["lower_bound"])))
        st.plotly_chart(style_fig(fig, 330, legend=False).update_yaxes(title="kWh per day"), width="stretch")
    with d2:
        section("Cumulative bill")
        days_n = np.arange(1, len(fc_day) + 1)
        cum = fc_day.cumsum() * tariff_per_kwh
        fig = go.Figure()
        fig.add_scatter(x=fc_day.index, y=cum["upper_bound"] + days_n * standing_charge_per_day, mode="lines",
                        line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=fc_day.index, y=cum["lower_bound"] + days_n * standing_charge_per_day, mode="lines",
                        line=dict(width=0), fill="tonexty", fillcolor=rgba(C["violet"], 0.2), name="Range")
        fig.add_scatter(x=fc_day.index, y=cum["predicted_kwh"] + days_n * standing_charge_per_day,
                        mode="lines+markers", line=dict(color=C["violet"], width=2.5), marker=dict(size=5),
                        name="Expected bill", hovertemplate="%{x|%d %b}<br>£%{y:.2f}<extra></extra>")
        st.plotly_chart(style_fig(fig, 330).update_yaxes(title="£ so far", tickprefix="£"), width="stretch")

    b1, b2 = st.columns([1.2, 1])
    with b1:
        section("Bill breakdown")
        bill_table = pd.DataFrame({
            "Item": ["Forecast energy use", "Unit rate", "Energy cost", "Standing charge",
                     "Total estimated bill", "Lower estimate", "Upper estimate"],
            "Value": [f"{bill['total_kwh']:.2f} kWh", f"£{tariff_per_kwh:.2f} per kWh", f"£{bill['unit_cost']:.2f}",
                      f"£{bill['standing_cost']:.2f} (£{standing_charge_per_day:.2f}/day)", f"£{bill['total_bill']:.2f}",
                      f"£{bill['lower_bill']:.2f}", f"£{bill['upper_bill']:.2f}"],
        })
        st.dataframe(bill_table, hide_index=True, width="stretch")
        st.download_button("⬇️ Download forecast (CSV)", forecast.to_csv(index=False).encode(),
                           file_name="wattwise_forecast.csv", mime="text/csv")
    with b2:
        section("Bill composition")
        donut = go.Figure(go.Pie(labels=["Energy used", "Standing charge"],
                                 values=[bill["unit_cost"], bill["standing_cost"]], hole=0.62,
                                 marker=dict(colors=[C["cyan"], C["violet"]], line=dict(color=C["bg"], width=2))))
        donut.update_layout(annotations=[dict(text=f"<b>£{bill['total_bill']:.0f}</b>", showarrow=False,
                                              font=dict(size=20, color=C["text"]))])
        st.plotly_chart(style_fig(donut, 280), width="stretch")

# =========================================================
# TAB 5: Actions
# =========================================================
with tabs[4]:
    seen, recs = set(), []
    for r in recommendations:
        if r["action"] not in seen:
            seen.add(r["action"])
            recs.append(r)
    if not recs:
        st.success("🌟 No wasteful patterns detected in this period, so there are no actions to suggest.")
    else:
        total_kwh = sum(r["estimated_monthly_saving_kwh"] for r in recs)
        total_gbp = sum(r["estimated_monthly_saving_gbp"] for r in recs)
        k = st.columns(3)
        k[0].markdown(kpi("Possible saving", f"£{total_gbp:.2f}", "per month (estimate)", C["green"]), unsafe_allow_html=True)
        k[1].markdown(kpi("Energy", f"{total_kwh:.1f}", "per month (estimate)", C["cyan"], unit="kWh"), unsafe_allow_html=True)
        k[2].markdown(kpi("Suggested checks", f"{len(recs)}", "from detected patterns", C["violet"]), unsafe_allow_html=True)

        left, right = st.columns([1.3, 1])
        with left:
            section("Recommended actions", "Mapped from the anomaly patterns found. Savings are rough, assumption-based estimates.")
            for r in sorted(recs, key=lambda x: -x["estimated_monthly_saving_gbp"]):
                color = PATTERN_COLORS.get(r["pattern_type"], C["muted"])
                saving = (f"Estimated saving ≈ {r['estimated_monthly_saving_kwh']} kWh "
                          f"(£{r['estimated_monthly_saving_gbp']:.2f}) per month"
                          if r["estimated_monthly_saving_gbp"] > 0 else "Safety check: no saving estimate")
                st.markdown(
                    f'<div class="rec" style="border-left:4px solid {color}">'
                    f'<span class="tag" style="--accent:{color}">{PATTERN_LABELS.get(r["pattern_type"], r["pattern_type"])}</span>'
                    f'<div class="rec-title" style="margin-top:.35rem">{r["action"]}</div>'
                    f'<div class="rec-text">{r["description"]}</div><div class="rec-save">💷 {saving}</div></div>',
                    unsafe_allow_html=True)
        with right:
            section("Savings by action")
            sv = pd.DataFrame(recs).sort_values("estimated_monthly_saving_gbp")
            sv = sv[sv["estimated_monthly_saving_gbp"] > 0]
            if sv.empty:
                st.caption("No monetary savings to chart.")
            else:
                short = sv["action"].str.slice(0, 42) + np.where(sv["action"].str.len() > 42, "…", "")
                fig = go.Figure(go.Bar(y=short, x=sv["estimated_monthly_saving_gbp"], orientation="h",
                                       marker_color=[PATTERN_COLORS.get(p, C["muted"]) for p in sv["pattern_type"]],
                                       text=[f"£{v:.2f}" for v in sv["estimated_monthly_saving_gbp"]],
                                       textposition="outside", hovertext=sv["action"], hoverinfo="text+x"))
                st.plotly_chart(style_fig(fig, 90 + 60 * len(sv), legend=False)
                                .update_xaxes(title="£ per month", tickprefix="£"), width="stretch")

# =========================================================
# TAB 6: Usage Explorer
# =========================================================
with tabs[5]:
    section("Weekly rhythm", "Average kWh for every weekday and hour: the household's normal pattern.")
    heat = active_df.assign(dow=active_df["timestamp"].dt.day_of_week, hour=active_df["timestamp"].dt.hour) \
        .pivot_table(index="dow", columns="hour", values="kwh", aggfunc="mean").reindex(range(7))
    fig = go.Figure(go.Heatmap(
        z=heat.values, x=[f"{h:02d}:00" for h in heat.columns], y=DAYS,
        colorscale=[[0, "#05060A"], [0.25, "#1E3A8A"], [0.55, C["cyan"]], [0.8, C["amber"]], [1, C["red"]]],
        colorbar=dict(title="kWh"), hovertemplate="%{y} %{x}<br>%{z:.2f} kWh<extra></extra>", xgap=2, ygap=2))
    st.plotly_chart(style_fig(fig, 330, legend=False).update_yaxes(autorange="reversed"), width="stretch")

    e1, e2 = st.columns(2)
    with e1:
        span_long = timespan_days > 70
        section("Monthly totals" if span_long else "Weekly totals")
        totals = active_df.set_index("timestamp")["kwh"].resample("MS" if span_long else "W-MON", label="left").sum()
        fig = go.Figure(go.Bar(x=totals.index, y=totals.values,
                               marker=dict(color=totals.values, colorscale=[[0, C["blue"]], [1, C["violet"]]]),
                               text=[f"{v:.0f}" for v in totals.values], textposition="outside",
                               hovertemplate="%{x|%b %Y}<br>%{y:.1f} kWh<extra></extra>" if span_long
                               else "Week of %{x|%d %b}<br>%{y:.1f} kWh<extra></extra>"))
        st.plotly_chart(style_fig(fig, 330, legend=False).update_yaxes(title="kWh"), width="stretch")
    with e2:
        section("Load duration curve", "Hours sorted from highest to lowest use: a steep start means short, heavy peaks.")
        sorted_kwh = np.sort(active_df["kwh"].to_numpy())[::-1]
        pct = np.linspace(0, 100, len(sorted_kwh))
        fig = go.Figure(go.Scatter(x=pct, y=sorted_kwh, mode="lines", fill="tozeroy",
                                   line=dict(color=C["amber"], width=2), fillcolor=rgba(C["amber"], 0.15)))
        st.plotly_chart(style_fig(fig, 330, legend=False).update_xaxes(title="% of hours", ticksuffix="%")
                        .update_yaxes(title="kWh per hour"), width="stretch")

    e3, e4 = st.columns(2)
    with e3:
        section("Temperature vs daily use")
        if "temperature" in active_df.columns and active_df["temperature"].notna().any():
            dd = active_df.set_index("timestamp").resample("D").agg({"kwh": "sum", "temperature": "mean"}).dropna()
            dd = dd[dd["kwh"] > 0]
            fig = go.Figure(go.Scatter(x=dd["temperature"], y=dd["kwh"], mode="markers", name="Day",
                                       marker=dict(color=dd["temperature"], colorscale="RdBu_r", size=8,
                                                   line=dict(color=C["bg"], width=0.5)),
                                       hovertemplate="%{x:.1f} °C<br>%{y:.1f} kWh<extra></extra>"))
            if len(dd) > 5 and dd["temperature"].std() > 0:
                slope, intercept = np.polyfit(dd["temperature"], dd["kwh"], 1)
                xs = np.linspace(dd["temperature"].min(), dd["temperature"].max(), 50)
                fig.add_scatter(x=xs, y=slope * xs + intercept, mode="lines", name=f"Trend ({slope:+.2f} kWh per °C)",
                                line=dict(color=C["amber"], width=2, dash="dash"))
            st.plotly_chart(style_fig(fig, 330).update_xaxes(title="Mean temperature (°C)")
                            .update_yaxes(title="kWh per day"), width="stretch")
        else:
            st.caption("No temperature data for this period.")
    with e4:
        section("Distribution of hourly readings")
        fig = go.Figure(go.Histogram(x=active_df["kwh"], nbinsx=60, marker_color=C["violet"], opacity=0.85))
        st.plotly_chart(style_fig(fig, 330, legend=False).update_xaxes(title="kWh per hour")
                        .update_yaxes(title="Hours"), width="stretch")

    with st.expander("📄 Raw hourly data"):
        st.dataframe(active_df, hide_index=True, width="stretch", height=300)
        st.download_button("⬇️ Download hourly data (CSV)", active_df.to_csv(index=False).encode(),
                           file_name="wattwise_hourly.csv", mime="text/csv")

# =========================================================
# TAB 7: Model Performance
# =========================================================
with tabs[6]:
    anom_m = load_csv("reports/anomaly_metrics.csv")
    types_m = load_csv("reports/anomaly_type_breakdown.csv")
    fc_m = load_csv("reports/forecast_metrics.csv")
    tune_a = load_csv("reports/anomaly_tuning.csv")
    tune_f = load_csv("reports/forecast_tuning.csv")
    curve = load_csv("reports/learning_curve.csv")

    if anom_m is None or fc_m is None:
        st.warning("Run `python src/run_pipeline.py` to create the evaluation results.")
    else:
        ifr, zr = anom_m.iloc[0], anom_m.iloc[1]
        rf_row = fc_m.iloc[0]
        naive_row = fc_m[fc_m["Model"].str.contains("Repeat")].iloc[0]
        k = st.columns(4)
        k[0].markdown(kpi("Anomaly F1", f"{ifr['F1-Score']:.2f}", f"Z-score baseline {zr['F1-Score']:.2f}", C["green"]),
                      unsafe_allow_html=True)
        k[1].markdown(kpi("Precision / recall", f"{ifr['Precision']:.2f} / {ifr['Recall']:.2f}",
                          "on injected test anomalies", C["cyan"]), unsafe_allow_html=True)
        k[2].markdown(kpi("Forecast MAE", f"{rf_row['MAE (kWh)']:.3f}", f"repeat last week {naive_row['MAE (kWh)']:.3f}",
                          C["violet"], unit="kWh"), unsafe_allow_html=True)
        k[3].markdown(kpi("30-day cost error", f"£{rf_row['Mean Energy Cost Error (GBP)']:.2f}",
                          f"repeat last week £{naive_row['Mean Energy Cost Error (GBP)']:.2f}", C["amber"]),
                      unsafe_allow_html=True)

        p1, p2 = st.columns(2)
        with p1:
            section("Anomaly detection vs baseline", "Last 3 months of 2013, 3% injected anomalies.")
            fig = go.Figure()
            for (_, r), color, name in zip(anom_m.iterrows(), [C["cyan"], C["muted"]], ["Isolation Forest", "Z-score baseline"]):
                vals = [r["Precision"], r["Recall"], r["F1-Score"]]
                fig.add_bar(x=["Precision", "Recall", "F1"], y=vals, name=name, marker_color=color,
                            text=[f"{v:.2f}" for v in vals], textposition="outside")
            st.plotly_chart(style_fig(fig, 340).update_yaxes(range=[0, 1.05]), width="stretch")
        with p2:
            section("Recall by anomaly type")
            if types_m is not None:
                labels = {"spike": "Spike", "sustained_overnight": "High overnight", "sudden_drop": "Sudden drop"}
                x = [labels.get(t, t) for t in types_m["Anomaly Type"]]
                fig = go.Figure()
                fig.add_bar(x=x, y=types_m["Isolation Forest Recall"], name="Isolation Forest", marker_color=C["cyan"],
                            text=[f"{v:.0%}" for v in types_m["Isolation Forest Recall"]], textposition="outside")
                fig.add_bar(x=x, y=types_m["Z-Score Baseline Recall"], name="Z-score baseline", marker_color=C["muted"],
                            text=[f"{v:.0%}" for v in types_m["Z-Score Baseline Recall"]], textposition="outside")
                st.plotly_chart(style_fig(fig, 340).update_yaxes(range=[0, 1.1], tickformat=".0%"), width="stretch")

        p3, p4 = st.columns(2)
        with p3:
            section("Forecast error (December 2013, 50 homes)")
            short = {"Random Forest Forecaster": "Random Forest", "Naive Baseline (Repeat Last Week)": "Repeat last week",
                     "4-Week Median Baseline": "4-week median"}
            names = [short.get(m, m) for m in fc_m["Model"]]
            fig = go.Figure()
            fig.add_bar(x=names, y=fc_m["MAE (kWh)"], name="MAE", marker_color=C["violet"],
                        text=[f"{v:.3f}" for v in fc_m["MAE (kWh)"]], textposition="outside")
            fig.add_bar(x=names, y=fc_m["RMSE (kWh)"], name="RMSE", marker_color=C["blue"],
                        text=[f"{v:.3f}" for v in fc_m["RMSE (kWh)"]], textposition="outside")
            st.plotly_chart(style_fig(fig, 340).update_yaxes(title="kWh"), width="stretch")
        with p4:
            section("Mean 30-day energy cost error")
            fig = go.Figure(go.Bar(x=names, y=fc_m["Mean Energy Cost Error (GBP)"],
                                   marker_color=[C["green"], C["muted"], C["muted"]],
                                   text=[f"£{v:.2f}" for v in fc_m["Mean Energy Cost Error (GBP)"]], textposition="outside"))
            st.plotly_chart(style_fig(fig, 340, legend=False).update_yaxes(title="£ per household", tickprefix="£"),
                            width="stretch")

        section("Hyperparameter tuning", "Chosen on validation periods before the test months (July–September for "
                "anomalies, November for forecasting).")
        t1, t2 = st.columns(2)
        with t1:
            if tune_a is not None and "features" in tune_a.columns:
                fig = go.Figure()
                palette = {256: C["blue"], 1024: C["violet"], 4096: C["cyan"]}
                for (feat, samples), grp in tune_a.sort_values("contamination").groupby(["features", "max_samples"]):
                    original = feat.startswith("original")
                    if original and samples != 256:
                        continue
                    fig.add_scatter(x=grp["contamination"], y=grp["f1"], mode="lines+markers",
                                    name=f"{'Original features' if original else 'Tuned features'}, {samples} samples",
                                    line=dict(color=C["muted"] if original else palette.get(samples, C["text"]),
                                              dash="dot" if original else "solid", width=2.5))
                best = tune_a.iloc[tune_a["f1"].idxmax()]
                fig.add_scatter(x=[best["contamination"]], y=[best["f1"]], mode="markers", name="Chosen",
                                marker=dict(symbol="star", size=18, color=C["amber"], line=dict(color="white", width=1)))
                fig.update_layout(title=dict(text="Isolation Forest: validation F1", font=dict(size=14, color=C["muted"])))
                st.plotly_chart(style_fig(fig, 400).update_layout(legend=dict(orientation="h", y=-0.22, yanchor="top", x=0, xanchor="left"), margin=dict(b=80)).update_xaxes(title="Contamination").update_yaxes(title="F1"),
                                width="stretch")
        with t2:
            if tune_f is not None:
                fig = go.Figure(go.Scatter(
                    x=tune_f["MAE"], y=tune_f["RMSE"], mode="markers", name="Setting",
                    marker=dict(size=11, color=tune_f["min_samples_leaf"], colorscale=[[0, C["cyan"]], [1, C["violet"]]],
                                colorbar=dict(title="Min leaf"), line=dict(color=C["bg"], width=1)),
                    customdata=tune_f[["min_samples_leaf", "max_samples", "max_features"]],
                    hovertemplate="leaf %{customdata[0]}, sample %{customdata[1]}, features %{customdata[2]}"
                                  "<br>MAE %{x:.4f}, RMSE %{y:.4f}<extra></extra>"))
                best = tune_f.iloc[tune_f["RMSE"].idxmin()]
                fig.add_scatter(x=[best["MAE"]], y=[best["RMSE"]], mode="markers", name="Chosen",
                                marker=dict(symbol="star", size=18, color=C["amber"], line=dict(color="white", width=1)))
                fig.update_layout(title=dict(text="Random Forest: 30 settings on validation", font=dict(size=14, color=C["muted"])))
                st.plotly_chart(style_fig(fig, 400).update_layout(legend=dict(orientation="h", y=-0.22, yanchor="top", x=0, xanchor="left"), margin=dict(b=80)).update_xaxes(title="MAE (kWh)").update_yaxes(title="RMSE (kWh)"),
                                width="stretch")

        if curve is not None:
            section("Is the training data enough?",
                    "Both models retrained on 10, 20, 35 and 50 households and tested on all 50. "
                    "The scores level off, so more households would add little.")
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_scatter(x=curve["households_for_training"], y=curve["anomaly_f1"], mode="lines+markers",
                            name="Anomaly F1 (higher is better)", line=dict(color=C["cyan"], width=3),
                            marker=dict(size=10), secondary_y=False)
            fig.add_scatter(x=curve["households_for_training"], y=curve["forecast_mae_kwh"], mode="lines+markers",
                            name="Forecast MAE in kWh (lower is better)", line=dict(color=C["amber"], width=3),
                            marker=dict(size=10, symbol="diamond"), secondary_y=True)
            style_fig(fig, 360)
            fig.update_xaxes(title="Households used for training", tickvals=curve["households_for_training"])
            fig.update_yaxes(title="F1", range=[0.5, 0.85], secondary_y=False)
            fig.update_yaxes(title="MAE (kWh)", range=[0.38, 0.43], secondary_y=True, showgrid=False)
            c1, c2 = st.columns([2, 1])
            c1.plotly_chart(fig, width="stretch")
            last = curve.iloc[-1]
            c2.markdown(kpi("Training data used", f"{int(last['forecast_training_rows']):,}",
                            f"forecast rows · {int(last['anomaly_training_hours']):,} hours for the anomaly model",
                            C["violet"], unit="rows"), unsafe_allow_html=True)
            c2.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)
            c2.markdown(kpi("Full training time", f"{last['train_seconds_if'] + last['train_seconds_rf']:.0f} s",
                            "both models on a laptop CPU (no GPU needed)", C["green"]), unsafe_allow_html=True)

        with st.expander("📋 Full metric tables"):
            st.dataframe(anom_m, hide_index=True, width="stretch")
            st.dataframe(fc_m, hide_index=True, width="stretch")
            if types_m is not None:
                st.dataframe(types_m, hide_index=True, width="stretch")

# =========================================================
# TAB 8: About
# =========================================================
with tabs[7]:
    left, right = st.columns([1.4, 1])
    with left:
        section("How WattWise AI works")
        diagram = ROOT / "reports/figures/system_pipeline_diagram.png"
        if diagram.exists():
            st.image(str(diagram), width="stretch")
        st.markdown(
            """
**1. Data.** Half-hourly readings are cleaned, short gaps are filled, and readings are summed into hours.
Temperature and UK bank holidays are added.

**2. Anomaly detection.** An Isolation Forest scores each hour on six past-only features, such as the log
ratio to the household's usual level for that weekday and hour, and the change from yesterday and last week.
The first 7 days are a warm-up and are never flagged.

**3. Explanation and actions.** Each flagged hour is compared with the usual level and classified
(night-time spike, raised base load, evening peak, weather related, sudden drop). Each pattern maps to practical checks.

**4. Forecast and bill.** A Random Forest predicts every hour up to 30 days ahead from the last 4 weeks of usage,
the calendar and a seasonal temperature estimate. The spread of its trees gives the bill range.
"""
        )
    with right:
        section("Dataset")
        st.markdown(
            f"""<div class="panel">
<b>Smart meters in London</b> (Kaggle, jeanmidev), from the UK Power Networks Low Carbon London trial.<br><br>
• 50 households, all of 2013<br>• 875,976 half-hourly readings → 438,000 hourly rows<br>
• London hourly temperature (DarkSky) and UK bank holidays<br>• No fault labels: test anomalies are injected
</div>""", unsafe_allow_html=True)
        section("Technology")
        st.markdown(" ".join(f'<span class="chip">{t}</span>' for t in
                             ["Python 3.12", "scikit-learn", "pandas", "Streamlit", "Plotly", "Isolation Forest",
                              "Random Forest", "pytest"]), unsafe_allow_html=True)
        section("Limitations")
        st.markdown(
            """
- 50 London homes for one year, chosen for complete data.
- Evaluation uses injected anomalies; high overnight usage is the hardest type (54% recall).
- Hourly forecasts are uncertain (about 44% total absolute error).
- Explanations are rules about deviations, not appliance-level causes; savings are estimates.
- The live monitor replays recorded data; it is not connected to a real meter.
"""
        )

st.markdown('<div class="footer">WattWise AI · AI2002 Semester Project · Data: Smart Meters in London (Low Carbon London trial, 2013)</div>',
            unsafe_allow_html=True)
