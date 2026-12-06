"""Generate a clear, high-resolution system architecture diagram."""
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def draw_diagram():
    fig, ax = plt.subplots(figsize=(12, 8), dpi=300)
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.08, 1.0)

    def box(x, y, w, h, text, subtext="", color="#2563EB"):
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.03",
            facecolor="#F0F7FF", edgecolor=color, linewidth=2
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.62, text, ha="center", va="center",
                fontsize=11, fontweight="bold", color="#0F172A")
        if subtext:
            ax.text(x + w / 2, y + h * 0.28, subtext, ha="center", va="center",
                    fontsize=8.5, color="#475569")

    def arrow(x1, y1, x2, y2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="->", color="#334155", lw=1.8, shrinkA=3, shrinkB=3)
        )

    # Stages
    box(0.25, 0.88, 0.50, 0.08, "1. Smart Meter Data Ingestion", "Raw Half-Hourly kWh (London Smart Meters, 2013, 50 households)")
    box(0.25, 0.74, 0.50, 0.08, "2. Preprocessing & Quality Cleaning", "Gap Interpolation (<=3 periods), Resampling, UK Context")
    box(0.25, 0.60, 0.50, 0.08, "3. Feature Engineering", "Past-only Profile Ratios, Rolling Statistics, Lags")

    arrow(0.50, 0.88, 0.50, 0.82)
    arrow(0.50, 0.74, 0.50, 0.68)

    # Branch left: Anomaly Detection
    box(0.05, 0.42, 0.40, 0.10, "4A. Isolation Forest Detector", "Unsupervised Partitioning on Deviation Space")
    arrow(0.40, 0.60, 0.25, 0.52)

    # Branch right: Forecasting
    box(0.55, 0.42, 0.40, 0.10, "4B. Random Forest Forecaster", "Direct 30-Day Hourly Forecast + Tree Spread")
    arrow(0.60, 0.60, 0.75, 0.52)

    # Explainability & Bill
    box(0.05, 0.26, 0.40, 0.09, "5A. Contextual Explainability", "Spike, Baseload, Drop Pattern Breakdown")
    arrow(0.25, 0.42, 0.25, 0.35)

    box(0.55, 0.26, 0.40, 0.09, "5B. Bill Estimation Engine", "Configurable UK Tariffs + Standing Charge")
    arrow(0.75, 0.42, 0.75, 0.35)

    # Recommendations
    box(0.05, 0.12, 0.40, 0.08, "6. Recommendation Engine", "Rule-based Mapping (kWh & £ savings)")
    arrow(0.25, 0.26, 0.25, 0.20)

    # Streamlit App
    box(0.20, -0.05, 0.60, 0.08, "7. Interactive Streamlit Interface (app/app.py)", "Live Execution, Diagnostics, Interactive Plotly Visualizations", color="#10B981")
    arrow(0.25, 0.10, 0.38, 0.05)
    arrow(0.75, 0.24, 0.62, 0.05)

    out_p = Path("reports/figures/system_pipeline_diagram.png")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_p, bbox_inches="tight", dpi=300)
    plt.close()
    print("Saved pipeline diagram to", out_p)

if __name__ == "__main__":
    draw_diagram()
