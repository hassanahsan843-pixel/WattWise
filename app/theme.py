"""
theme.py - "Storm" visual theme for the WattWise AI dashboard: near-black background,
electric accents, and an animated lightning layer behind the content.
"""

import plotly.graph_objects as go
import streamlit as st

C = {
    "bg": "#05060A",
    "card": "#0E1118",
    "card2": "#151A27",
    "border": "#232A3D",
    "text": "#EEF2F8",
    "muted": "#8B95A8",
    "cyan": "#22D3EE",
    "blue": "#60A5FA",
    "violet": "#A78BFA",
    "green": "#34D399",
    "amber": "#FACC15",   # electric yellow
    "red": "#F43F5E",
    "orange": "#FB923C",
}

PATTERN_COLORS = {
    "night_spike": C["violet"],
    "sustained_baseload": C["amber"],
    "evening_peak": C["orange"],
    "weather_related": C["blue"],
    "sudden_drop": C["cyan"],
    "unclassified": C["muted"],
    "normal": C["muted"],
}

PATTERN_LABELS = {
    "night_spike": "Night-time spike",
    "sustained_baseload": "Raised base load",
    "evening_peak": "Evening peak",
    "weather_related": "Weather related",
    "sudden_drop": "Sudden drop",
    "unclassified": "Unclassified",
    "normal": "Normal",
}


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


# One lightning bolt: a glow stroke under a bright core stroke, with side branches
_BOLT = """
<svg class="bolt" viewBox="0 0 200 420" style="{style}" xmlns="http://www.w3.org/2000/svg">
  <g fill="none" stroke-linecap="round" stroke-linejoin="round">
    <path d="M110 0 L96 62 L114 98 L86 168 L104 200 L74 276 L92 312 L64 420" stroke="#38BDF8" stroke-width="9" stroke-opacity="0.35"/>
    <path d="M114 98 L146 132 L138 168 M86 168 L56 196 L60 230 M74 276 L104 300" stroke="#38BDF8" stroke-width="6" stroke-opacity="0.3"/>
    <path d="M110 0 L96 62 L114 98 L86 168 L104 200 L74 276 L92 312 L64 420" stroke="#F0F9FF" stroke-width="2.6"/>
    <path d="M114 98 L146 132 L138 168 M86 168 L56 196 L60 230 M74 276 L104 300" stroke="#E0F2FE" stroke-width="1.4"/>
  </g>
</svg>"""

STORM = (
    '<div class="storm">'
    '<div class="glow"></div>'
    '<div class="flash" style="animation-duration:11s;animation-delay:1s"></div>'
    '<div class="flash" style="animation-duration:14s;animation-delay:6s"></div>'
    + _BOLT.format(style="left:26%;top:-2%;height:58vh;animation-duration:11s;animation-delay:1s")
    + _BOLT.format(style="right:6%;top:8%;height:46vh;transform:scaleX(-1);animation-duration:14s;animation-delay:6s")
    + _BOLT.format(style="left:58%;top:-6%;height:34vh;animation-duration:19s;animation-delay:11s")
    + '</div>'
)

CSS = f"""
<style>
    /* ---------- Base: near-black storm sky ---------- */
    .stApp {{
        background:
            radial-gradient(ellipse 80% 50% at 15% -10%, rgba(56,189,248,0.10), transparent 60%),
            radial-gradient(ellipse 70% 45% at 95% -5%, rgba(167,139,250,0.10), transparent 60%),
            radial-gradient(ellipse 90% 60% at 50% 120%, rgba(250,204,21,0.04), transparent 60%),
            {C['bg']};
    }}
    .stApp {{ isolation: isolate; }}
    [data-testid="stHeader"] {{ background: transparent; }}
    .block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1400px; }}
    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, rgba(14,17,24,0.97) 0%, rgba(5,6,10,0.97) 100%);
        border-right: 1px solid {C['border']};
        z-index: 5 !important;  /* keep the sidebar above the lightning layer */
    }}

    /* ---------- Lightning layer (behind everything) ---------- */
    .storm {{ position: fixed; inset: 0; pointer-events: none; z-index: -1; overflow: hidden; }}
    .storm .glow {{
        position: absolute; inset: -20%;
        background: radial-gradient(circle at 30% 20%, rgba(56,189,248,0.07), transparent 35%),
                    radial-gradient(circle at 75% 30%, rgba(167,139,250,0.07), transparent 35%);
        animation: drift 24s ease-in-out infinite alternate;
    }}
    .storm .flash {{
        position: absolute; inset: 0; opacity: 0;
        background: radial-gradient(ellipse 70% 55% at 50% 0%, rgba(186,230,253,0.16), transparent 70%);
        animation: flash 11s infinite;
    }}
    .storm .bolt {{
        position: absolute; opacity: 0; animation: strike 11s infinite;
        filter: drop-shadow(0 0 6px #7DD3FC) drop-shadow(0 0 22px #38BDF8);
    }}
    @keyframes strike {{
        0%, 58% {{ opacity: 0; }}
        59% {{ opacity: 0.85; }}
        60% {{ opacity: 0.1; }}
        61.5% {{ opacity: 0.7; }}
        65% {{ opacity: 0; }}
        100% {{ opacity: 0; }}
    }}
    @keyframes flash {{
        0%, 58% {{ opacity: 0; }}
        59% {{ opacity: 1; }}
        60% {{ opacity: 0.2; }}
        61.5% {{ opacity: 0.8; }}
        70% {{ opacity: 0; }}
        100% {{ opacity: 0; }}
    }}
    @keyframes drift {{ from {{ transform: translate(0, 0); }} to {{ transform: translate(4%, 3%); }} }}
    @media (prefers-reduced-motion: reduce) {{
        .storm .bolt, .storm .flash, .storm .glow, .live-dot, .hero {{ animation: none !important; }}
    }}

    /* ---------- Hero header ---------- */
    .hero {{
        background: linear-gradient(135deg, rgba(21,26,39,0.92) 0%, rgba(10,12,18,0.92) 100%);
        border: 1px solid {C['border']}; border-radius: 18px;
        padding: 1.4rem 1.8rem; margin-bottom: 1.1rem; position: relative; overflow: hidden;
        animation: charge 6s ease-in-out infinite;
    }}
    .hero::after {{
        content: ""; position: absolute; left: 0; right: 0; bottom: 0; height: 2px;
        background: linear-gradient(90deg, transparent, {C['cyan']}, {C['amber']}, {C['violet']}, transparent);
        background-size: 200% 100%; animation: current 4s linear infinite;
    }}
    @keyframes charge {{
        0%, 100% {{ box-shadow: 0 0 0 1px rgba(34,211,238,0.05), 0 0 30px rgba(34,211,238,0.06); }}
        50% {{ box-shadow: 0 0 0 1px rgba(34,211,238,0.18), 0 0 46px rgba(34,211,238,0.14); }}
    }}
    @keyframes current {{ from {{ background-position: 200% 0; }} to {{ background-position: -200% 0; }} }}
    .hero-title {{
        font-size: 2.2rem; font-weight: 850; letter-spacing: -0.02em; line-height: 1.15;
        background: linear-gradient(90deg, {C['amber']} 0%, {C['cyan']} 40%, {C['blue']} 65%, {C['violet']} 100%);
        -webkit-background-clip: text; background-clip: text; color: transparent;
    }}
    .hero-bolt {{ font-size: 2rem; filter: drop-shadow(0 0 10px rgba(250,204,21,0.8)); margin-right: .4rem; }}
    .hero-sub {{ color: {C['muted']}; font-size: 1.0rem; margin-top: 0.35rem; max-width: 980px; }}
    .chip {{
        display: inline-block; padding: 0.22rem 0.7rem; margin: 0.65rem 0.4rem 0 0;
        border-radius: 999px; font-size: 0.78rem; font-weight: 600;
        border: 1px solid {C['border']}; background: rgba(255,255,255,0.03); color: {C['text']};
    }}
    .chip b {{ color: {C['cyan']}; }}
    .live-dot {{
        display: inline-block; width: 9px; height: 9px; border-radius: 50%;
        background: {C['green']}; margin-right: 6px; animation: pulse 1.6s infinite;
    }}
    .live-dot.paused {{ background: {C['muted']}; animation: none; }}
    @keyframes pulse {{
        0% {{ box-shadow: 0 0 0 0 rgba(52,211,153,0.7); }}
        70% {{ box-shadow: 0 0 0 10px rgba(52,211,153,0); }}
        100% {{ box-shadow: 0 0 0 0 rgba(52,211,153,0); }}
    }}

    /* ---------- KPI cards with neon values ---------- */
    .kpi {{
        background: linear-gradient(160deg, rgba(21,26,39,0.95) 0%, rgba(12,14,20,0.95) 100%);
        border: 1px solid {C['border']}; border-radius: 14px;
        padding: 1rem 1.1rem; height: 100%; position: relative; overflow: hidden;
        transition: transform .15s ease, border-color .15s ease, box-shadow .15s ease;
    }}
    .kpi:hover {{ transform: translateY(-2px); border-color: var(--accent); box-shadow: 0 6px 28px var(--glow); }}
    .kpi::before {{
        content: ""; position: absolute; left: 0; top: 0; right: 0; height: 3px;
        background: linear-gradient(90deg, var(--accent), transparent);
    }}
    .kpi-label {{ font-size: 0.72rem; font-weight: 750; letter-spacing: 0.08em;
                  text-transform: uppercase; color: {C['muted']}; }}
    .kpi-value {{ font-size: 1.8rem; font-weight: 850; color: var(--accent); margin-top: 0.2rem;
                  text-shadow: 0 0 18px var(--glow); }}
    .kpi-unit {{ font-size: 0.95rem; color: {C['muted']}; font-weight: 600; text-shadow: none; }}
    .kpi-sub {{ font-size: 0.8rem; color: {C['muted']}; margin-top: 0.1rem; }}

    /* ---------- Sections, panels, alerts ---------- */
    .section {{ display: flex; align-items: center; gap: 0.6rem; margin: 1.3rem 0 0.4rem 0; }}
    .section-bar {{ width: 6px; height: 22px; border-radius: 3px;
                    background: linear-gradient(180deg, {C['amber']}, {C['cyan']});
                    box-shadow: 0 0 10px rgba(34,211,238,0.6); }}
    .section-title {{ font-size: 1.2rem; font-weight: 750; color: {C['text']}; }}
    .section-note {{ color: {C['muted']}; font-size: 0.86rem; margin: -0.2rem 0 0.6rem 0; }}
    .panel {{
        background: rgba(14,17,24,0.92); border: 1px solid {C['border']}; border-radius: 14px;
        padding: 1rem 1.2rem; margin-bottom: 0.8rem;
        transition: border-color .15s ease, box-shadow .15s ease;
    }}
    .panel:hover {{ border-color: rgba(34,211,238,0.5); box-shadow: 0 0 24px rgba(34,211,238,0.10); }}
    .feature-icon {{ font-size: 1.7rem; }}
    .feature-title {{ font-weight: 750; font-size: 1.05rem; color: {C['text']}; margin-top: 0.3rem; }}
    .feature-text {{ color: {C['muted']}; font-size: 0.9rem; margin-top: 0.25rem; }}
    .alert {{
        border-left: 4px solid var(--accent); background: rgba(14,17,24,0.92);
        border-radius: 0 10px 10px 0; padding: 0.55rem 0.8rem; margin-bottom: 0.45rem;
    }}
    .alert-time {{ font-size: 0.76rem; color: {C['muted']}; font-weight: 600; }}
    .alert-text {{ font-size: 0.88rem; color: {C['text']}; }}
    .tag {{
        display: inline-block; padding: 0.08rem 0.5rem; border-radius: 6px; font-size: 0.72rem;
        font-weight: 750; color: #05060A; background: var(--accent); margin-right: 0.35rem;
    }}
    .rec {{
        background: linear-gradient(160deg, rgba(21,26,39,0.95) 0%, rgba(12,14,20,0.95) 100%);
        border: 1px solid {C['border']}; border-radius: 14px; padding: 1rem 1.2rem; margin-bottom: 0.7rem;
    }}
    .rec-title {{ font-weight: 750; color: {C['text']}; font-size: 1.02rem; }}
    .rec-text {{ color: {C['muted']}; font-size: 0.9rem; margin-top: 0.25rem; }}
    .rec-save {{ color: {C['green']}; font-weight: 700; font-size: 0.88rem; margin-top: 0.45rem; }}

    /* ---------- Charts sit on dark glass panels ---------- */
    [data-testid="stPlotlyChart"] {{
        background: rgba(12,14,20,0.88); border: 1px solid {C['border']};
        border-radius: 14px; padding: 6px 8px;
    }}
    [data-testid="stDataFrame"], [data-testid="stMetric"], [data-testid="stExpander"] {{
        background: rgba(14,17,24,0.92); border-radius: 12px;
    }}
    [data-testid="stMetric"] {{ border: 1px solid {C['border']}; padding: 0.7rem 0.9rem; }}

    /* ---------- Tabs ---------- */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 0.3rem; background: rgba(14,17,24,0.95); padding: 0.35rem; border-radius: 12px;
        border: 1px solid {C['border']}; flex-wrap: wrap;
    }}
    .stTabs [data-baseweb="tab"] {{
        height: 2.5rem; padding: 0 0.95rem; border-radius: 9px; font-weight: 650; color: {C['muted']};
    }}
    .stTabs [data-baseweb="tab"]:hover {{ color: {C['text']}; background: rgba(255,255,255,0.03); }}
    .stTabs [aria-selected="true"] {{
        background: linear-gradient(90deg, rgba(34,211,238,0.16), rgba(250,204,21,0.10));
        color: {C['text']} !important; box-shadow: inset 0 0 0 1px rgba(34,211,238,0.35);
    }}
    .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}

    /* ---------- Buttons ---------- */
    .stButton > button[kind="primary"], .stDownloadButton > button {{
        box-shadow: 0 0 18px rgba(34,211,238,0.25);
    }}
    .stButton > button[kind="primary"] {{
        background: linear-gradient(90deg, #0891B2, #22D3EE); color: #05060A; font-weight: 750; border: 0;
    }}
    .footer {{ color: {C['muted']}; font-size: 0.78rem; text-align: center; margin-top: 2.5rem; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS + STORM, unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "", accent: str = C["cyan"], unit: str = "") -> str:
    unit_html = f' <span class="kpi-unit">{unit}</span>' if unit else ""
    return (f'<div class="kpi" style="--accent:{accent};--glow:{rgba(accent, 0.35)}">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}{unit_html}</div><div class="kpi-sub">{sub}</div></div>')


def section(title: str, note: str = "") -> None:
    html = f'<div class="section"><div class="section-bar"></div><div class="section-title">{title}</div></div>'
    if note:
        html += f'<div class="section-note">{note}</div>'
    st.markdown(html, unsafe_allow_html=True)


def style_fig(fig: go.Figure, height: int = 380, legend: bool = True) -> go.Figure:
    """Shared dark Plotly styling: transparent background (the panel shows through), soft grid."""
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=C["text"], size=12),
        margin=dict(l=10, r=10, t=40, b=10),
        hoverlabel=dict(bgcolor=C["card2"], bordercolor=C["border"], font_color=C["text"]),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                    bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.10)", zerolinecolor="rgba(148,163,184,0.18)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.10)", zerolinecolor="rgba(148,163,184,0.18)")
    return fig
