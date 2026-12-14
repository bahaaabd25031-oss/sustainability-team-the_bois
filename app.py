"""
app.py — Iraq Dust-Storm Early-Warning dashboard (Streamlit)
============================================================

Interactive front-end for Track 1 of the Data & AI Hackathon
(University of Baghdad – College of AI).

Run locally:     streamlit run app.py
Deploy:          push the repo to GitHub → share.streamlit.io → select app.py

Tabs
----
🏠 Overview     – the challenge, headline results, map of storm risk
🔮 Predict      – live, interactive dust-storm prediction with presets & what-if curves
🧹 Cleaning     – every data-quality fix, visualised (before → after)
📊 Insights     – exploratory analysis of storms by place, season and indicator
🤖 Model Lab    – model comparison, hybrid architecture, confusion matrix, ROC, importance
📁 Batch        – score a CSV (e.g. the official test file) and download the submission

All data processing and modelling is imported from ``dust_pipeline.py`` so the
app behaves exactly like the notebook and ``train.py``. Models are trained once
at start-up (≈15 s) and cached; no pickled model files are needed, which avoids
library-version mismatches on Streamlit Community Cloud.
"""

from __future__ import annotations

import inspect
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve

import dust_pipeline as dp

# ---------------------------------------------------------------------------
# Configuration – edit these two lines for your team
# ---------------------------------------------------------------------------
TEAM_NAME = "Your Team Name"
GITHUB_URL = "https://github.com/your-username/iraq-dust-storm"

ROOT = Path(__file__).resolve().parent
TRAIN_FILE = "iraq_dust_train.csv"
TEST_FILE = "iraq_dust_test.csv"

# Colour system: two validated colour-blind-safe class colours + neutrals.
CLEAR = "#00A888"     # no storm
STORM = "#E76624"     # dust storm
INK = "#E5E7EB"       # primary text on dark
MUTED = "#94A3B8"     # secondary text
GRID = "rgba(148,163,184,0.12)"
NEUTRAL_BAR = "#475569"
SEQ_SCALE = [[0.0, "#3A2418"], [0.5, "#E76624"], [1.0, "#FFD3B0"]]  # one-hue sequential
CLASS_COLORS = {"No storm": CLEAR, "Storm": STORM}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

st.set_page_config(
    page_title="Iraq Dust-Storm Early Warning",
    page_icon="🌪️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------------------------------------------------------------------------
# Streamlit-version helpers
# ---------------------------------------------------------------------------
def _stretch(fn) -> dict:
    """Return the right 'full width' keyword for this Streamlit version."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    version = tuple(int(p) for p in st.__version__.split(".")[:2] if p.isdigit())
    if "width" in params and version >= (1, 46):
        return {"width": "stretch"}
    if "use_container_width" in params:
        return {"use_container_width": True}
    return {}


PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


def show_chart(fig: go.Figure) -> None:
    """Render a Plotly figure full-width with our own theme (not Streamlit's)."""
    st.plotly_chart(fig, theme=None, config=PLOTLY_CONFIG, **_stretch(st.plotly_chart))


def show_table(df: pd.DataFrame, **kwargs) -> None:
    st.dataframe(df, hide_index=True, **_stretch(st.dataframe), **kwargs)


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=IBM+Plex+Sans+Arabic:wght@400;600;700&display=swap');

html, body, [data-testid="stAppViewContainer"], .stMarkdown, button, input, textarea {
    font-family: 'Inter', 'IBM Plex Sans Arabic', system-ui, sans-serif;
}
[data-testid="stAppViewContainer"] {
    background:
      radial-gradient(1200px 500px at 85% -10%, rgba(231,102,36,0.10), transparent 60%),
      radial-gradient(900px 400px at -10% 10%, rgba(0,168,136,0.07), transparent 60%),
      #0B1220;
}
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1320px; }
#MainMenu, footer { visibility: hidden; }

/* ---------- hero ---------- */
.hero {
    position: relative; overflow: hidden;
    border-radius: 22px; padding: 34px 38px 30px 38px; margin-bottom: 18px;
    background: linear-gradient(120deg, #111A2E 0%, #1B1A2A 45%, #3A2216 80%, #6B3418 100%);
    border: 1px solid rgba(231,102,36,0.25);
    box-shadow: 0 20px 60px -30px rgba(231,102,36,0.45);
}
.hero::after {
    content: ""; position: absolute; inset: 0; pointer-events: none;
    background-image: radial-gradient(rgba(255,214,170,0.18) 1px, transparent 1.4px);
    background-size: 22px 22px; mask-image: linear-gradient(90deg, transparent 35%, black 100%);
    -webkit-mask-image: linear-gradient(90deg, transparent 35%, black 100%);
}
.hero h1 { font-size: 2.35rem; font-weight: 800; letter-spacing: -0.02em; margin: 6px 0 2px 0; color: #F8FAFC; }
.hero .ar { font-family: 'IBM Plex Sans Arabic', sans-serif; direction: rtl; text-align: left;
            font-size: 1.15rem; color: #FDBA8C; margin: 0 0 12px 0; font-weight: 600; }
.hero p.lead { color: #CBD5E1; font-size: 1.02rem; max-width: 760px; margin: 0; line-height: 1.55; }
.badges { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 8px; }
.badge { font-size: .74rem; font-weight: 600; letter-spacing: .03em; padding: 4px 11px; border-radius: 999px;
         background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.12); color: #E2E8F0; }
.badge.hot { background: rgba(231,102,36,0.18); border-color: rgba(231,102,36,0.5); color: #FFD3B0; }

/* ---------- KPI cards ---------- */
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 14px; margin: 6px 0 18px 0; }
.kpi { background: linear-gradient(180deg, rgba(30,41,59,0.75), rgba(19,28,46,0.75));
       border: 1px solid rgba(148,163,184,0.16); border-radius: 16px; padding: 16px 18px; position: relative; }
.kpi::before { content: ""; position: absolute; left: 0; top: 14px; bottom: 14px; width: 3px; border-radius: 3px;
               background: var(--accent, #E76624); }
.kpi .label { color: #94A3B8; font-size: .78rem; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; }
.kpi .value { color: #F8FAFC; font-size: 1.85rem; font-weight: 800; letter-spacing: -0.02em; margin-top: 4px; }
.kpi .sub { color: #94A3B8; font-size: .82rem; margin-top: 2px; }

/* ---------- panels & text ---------- */
.panel { background: rgba(19,28,46,0.7); border: 1px solid rgba(148,163,184,0.14);
         border-radius: 16px; padding: 18px 20px; margin-bottom: 14px; }
.panel h4 { margin: 0 0 6px 0; color: #F1F5F9; font-size: 1.02rem; }
.panel p, .panel li { color: #CBD5E1; font-size: .93rem; line-height: 1.55; }
.group-title { font-size: .8rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
               color: #FDBA8C; margin: 14px 0 4px 0; padding-bottom: 6px; border-bottom: 1px solid rgba(148,163,184,0.15); }
.section-title { font-size: 1.25rem; font-weight: 700; color: #F1F5F9; margin: 10px 0 2px 0; }
.section-sub { color: #94A3B8; font-size: .92rem; margin-bottom: 10px; }
.insight { border-left: 3px solid #E76624; background: rgba(231,102,36,0.07); padding: 10px 14px;
           border-radius: 0 12px 12px 0; color: #E2E8F0; font-size: .92rem; margin: 6px 0 14px 0; }
.insight.teal { border-color: #00A888; background: rgba(0,168,136,0.07); }

/* ---------- verdict ---------- */
.verdict { border-radius: 18px; padding: 18px 22px; margin-bottom: 10px; }
.verdict.storm { background: linear-gradient(135deg, rgba(231,102,36,0.28), rgba(231,102,36,0.08));
                 border: 1px solid rgba(231,102,36,0.6); }
.verdict.clear { background: linear-gradient(135deg, rgba(0,168,136,0.25), rgba(0,168,136,0.06));
                 border: 1px solid rgba(0,168,136,0.55); }
.verdict .big { font-size: 1.55rem; font-weight: 800; color: #F8FAFC; letter-spacing: -0.01em; }
.verdict .small { color: #CBD5E1; font-size: .9rem; margin-top: 4px; }
.chip { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: .76rem; font-weight: 600;
        background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.14); color: #E2E8F0; margin: 6px 6px 0 0; }

/* ---------- hybrid flow diagram ---------- */
.flow { display: flex; align-items: stretch; gap: 10px; flex-wrap: wrap; margin: 6px 0 4px 0; }
.flow .node { flex: 1 1 150px; background: rgba(30,41,59,0.8); border: 1px solid rgba(148,163,184,0.2);
              border-radius: 14px; padding: 12px 14px; color: #E2E8F0; font-size: .86rem; }
.flow .node b { display: block; color: #F8FAFC; font-size: .95rem; margin-bottom: 3px; }
.flow .node.det { border-color: rgba(231,102,36,0.55); }
.flow .node.ew { border-color: rgba(0,168,136,0.55); }
.flow .arrow { align-self: center; color: #64748B; font-size: 1.4rem; }

/* ---------- tabs ---------- */
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid rgba(148,163,184,0.15); }
.stTabs [data-baseweb="tab"] { padding: 10px 16px; border-radius: 10px 10px 0 0; font-weight: 600; }
.stTabs [aria-selected="true"] { background: rgba(231,102,36,0.10); }

.footer { text-align: center; color: #64748B; font-size: .82rem; margin-top: 36px; padding-top: 16px;
          border-top: 1px solid rgba(148,163,184,0.12); }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# The look is designed for the dark theme in .streamlit/config.toml.
try:
    _theme_base = st.get_option("theme.base")
except Exception:  # option name changed in a future version
    _theme_base = "dark"
if _theme_base != "dark":
    st.warning("Theme file missing: add `.streamlit/config.toml` (from the project zip) to the repository "
               "and reboot the app for the intended dark design.", icon="🎨")


def kpis(items) -> None:
    """Render KPI cards. items = [(label, value, sub, accent_hex), ...]."""
    cards = "".join(
        f'<div class="kpi" style="--accent:{a}"><div class="label">{l}</div>'
        f'<div class="value">{v}</div><div class="sub">{s}</div></div>'
        for l, v, s, a in items
    )
    st.markdown(f'<div class="kpi-grid">{cards}</div>', unsafe_allow_html=True)


def section(title: str, sub: str = "") -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if sub:
        st.markdown(f'<div class="section-sub">{sub}</div>', unsafe_allow_html=True)


def insight(text: str, teal: bool = False) -> None:
    st.markdown(f'<div class="insight{" teal" if teal else ""}">{text}</div>', unsafe_allow_html=True)


def style(fig: go.Figure, height: int = 360, legend: bool = True) -> go.Figure:
    """Apply the dashboard's Plotly look: transparent, recessive grid, Inter font."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#CBD5E1", size=13),
        margin=dict(l=10, r=10, t=40, b=10),
        hoverlabel=dict(bgcolor="#1E293B", bordercolor="#334155", font=dict(color="#F1F5F9")),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
        title_font=dict(size=15, color="#F1F5F9"),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor="rgba(148,163,184,0.25)")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="rgba(148,163,184,0.25)")
    return fig


# ---------------------------------------------------------------------------
# Data & models (cached)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_raw():
    """Read the two CSVs from data/ (preferred) or the repo root."""
    return pd.read_csv(dp.find_data_file(TRAIN_FILE, ROOT)), pd.read_csv(dp.find_data_file(TEST_FILE, ROOT))


# Friendly stop (instead of a traceback) if the dataset was not uploaded.
_missing = [f for f in (TRAIN_FILE, TEST_FILE) if dp.find_data_file(f, ROOT) is None]
if _missing:
    st.error(
        "**Dataset not found:** " + ", ".join(f"`{f}`" for f in _missing) + "\n\n"
        "Upload the CSV files to a `data/` folder in the GitHub repository "
        "(or next to `app.py`), then reboot the app from *Manage app → Reboot*."
    )
    st.stop()


@st.cache_resource(show_spinner=False)
def get_experiment():
    """Clean, cross-validate, validate and refit every model (runs once)."""
    train_raw, _ = load_raw()
    return dp.run_experiment(train_raw)


train_raw, test_raw = load_raw()
with st.spinner("🌪️ Cleaning data and training models — first load takes ~15 seconds…"):
    res = get_experiment()

train = res.train_clean.copy()
train["Class"] = np.where(train[dp.TARGET] == 1, "Storm", "No storm")
best = res.leaderboard.iloc[0]
report = res.report


# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------
st.markdown(
    f"""
<div class="hero">
  <div class="badges">
    <span class="badge hot">TRACK 1 · ENVIRONMENT</span>
    <span class="badge">SDG 13 · Climate action</span>
    <span class="badge">SDG 15 · Life on land</span>
    <span class="badge">University of Baghdad · College of AI</span>
  </div>
  <h1>🌪️ Iraq Dust-Storm Early Warning</h1>
  <div class="ar">نظام ذكي للتنبؤ بموجات الغبار وتدهور الغطاء النباتي في العراق</div>
  <p class="lead">A machine-learning system that predicts dust storms across five Iraqi governorates from
  temperature, humidity, wind, pressure, vegetation (NDVI) and airborne dust — and still forecasts
  storm risk when the dust sensor is offline.</p>
</div>
""",
    unsafe_allow_html=True,
)

tabs = st.tabs(["🏠 Overview", "🔮 Predict", "🧹 Data Cleaning", "📊 Insights", "🤖 Model Lab", "📁 Batch & Submission"])


# ===========================================================================
# TAB 1 — Overview
# ===========================================================================
with tabs[0]:
    kpis([
        ("Best model F1 (CV)", f"{best['CV_F1_mean']:.3f}", f"± {best['CV_F1_std']:.3f} across 5 folds", STORM),
        ("Validation accuracy", f"{best['Val_Accuracy']:.0%}", f"F1 {best['Val_F1']:.3f} · AUC {best['Val_ROC_AUC']:.3f}", STORM),
        ("Forecast without PM10", f"{res.early_warning_metrics['F1']:.2f} F1",
         f"AUC {res.early_warning_metrics['ROC_AUC']:.2f} · weather + vegetation only", CLEAR),
        ("Clean training records", f"{report.rows_out}", f"from {report.rows_in} raw · {report.duplicates_removed} duplicates", NEUTRAL_BAR),
        ("Data issues fixed", f"{report.governorate_rows_fixed + report.total_outliers + report.duplicates_removed}",
         f"{report.governorate_rows_fixed} names · {report.total_outliers} outliers · {report.duplicates_removed} dups", NEUTRAL_BAR),
    ])

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        section("Where do dust storms strike?", "Share of recorded days with a dust storm, per governorate (training data).")
        gov = (
            train.groupby("Governorate")
            .agg(storm_rate=(dp.TARGET, "mean"), records=(dp.TARGET, "size"),
                 ndvi=("NDVI_Index", "median"), pm10=("PM10_ug_m3", "median"))
            .reset_index()
        )
        gov["lat"] = gov["Governorate"].map(lambda g: dp.GOVERNORATE_COORDS[g][0])
        gov["lon"] = gov["Governorate"].map(lambda g: dp.GOVERNORATE_COORDS[g][1])
        gov["Storm rate"] = (gov["storm_rate"] * 100).round(0)
        gov["label"] = gov["Governorate"] + " · " + gov["Storm rate"].astype(int).astype(str) + "%"
        fig = px.scatter_geo(
            gov, lat="lat", lon="lon", size="records", color="Storm rate", text="label",
            color_continuous_scale=SEQ_SCALE, range_color=[0, 100], size_max=42,
            hover_name="Governorate",
            hover_data={"lat": False, "lon": False, "label": False, "records": True,
                        "Storm rate": ":.0f", "ndvi": ":.2f", "pm10": ":.0f"},
        )
        fig.update_traces(textposition="top center", textfont=dict(color="#F1F5F9", size=12),
                          marker=dict(line=dict(color="#0B1220", width=2)))
        fig.update_geos(
            projection_type="mercator", lataxis_range=[28.6, 38.2], lonaxis_range=[38.3, 49.2],
            showcountries=True, countrycolor="rgba(148,163,184,0.45)", showcoastlines=False,
            showland=True, landcolor="#18233A", showocean=True, oceancolor="#0E1626",
            showlakes=False, showrivers=True, rivercolor="rgba(56,189,248,0.35)",
            bgcolor="rgba(0,0,0,0)", showframe=False,
        )
        fig.update_layout(coloraxis_colorbar=dict(title="Storm %", thickness=10, len=0.6))
        show_chart(style(fig, height=470, legend=False))

    with right:
        section("The challenge", "")
        st.markdown(
            """
<div class="panel">
<p>Iraq faces increasingly frequent dust storms driven by drought, heat and the loss of green cover.
They close airports, fill hospitals with respiratory cases and damage crops.</p>
<p>Our goal: <b>predict whether a given day in a governorate is a dust-storm day</b> (binary classification)
from climate and environmental indicators — after cleaning a deliberately messy dataset.</p>
</div>
""",
            unsafe_allow_html=True,
        )
        section("Our approach", "")
        st.markdown(
            f"""
<div class="panel">
<ol>
<li><b>Clean</b> — unify {train_raw['Governorate'].nunique()} governorate spellings into 5, neutralise
{report.total_outliers} impossible readings, remove {report.duplicates_removed} duplicates.</li>
<li><b>Engineer</b> — cyclical season features, one-hot governorate, median imputation + missing flags, standard scaling — all inside a leak-proof pipeline.</li>
<li><b>Model</b> — compare 5 models with stratified 5-fold CV; the winner is a <b>hybrid</b>:
a Gradient-Boosting <span style="color:{STORM}">detector</span> plus a Random-Forest
<span style="color:{CLEAR}">early-warning</span> model for when PM10 is missing.</li>
<li><b>Deliver</b> — <code>submission_track1.csv</code> for all 100 test records, and this app.</li>
</ol>
</div>
""",
            unsafe_allow_html=True,
        )
        insight("👉 Try the <b>🔮 Predict</b> tab to test the model with your own conditions.")


# ===========================================================================
# TAB 2 — Live prediction
# ===========================================================================
PRESETS = {
    "🏜️ Shamal storm · Anbar": dict(gov="Anbar", d=date(2026, 6, 15), t=46.0, h=12.0, w=42.0, p=1003.0, n=0.05, pm_on=True, pm=900.0),
    "🌿 Calm spring · Nineveh": dict(gov="Nineveh", d=date(2026, 3, 20), t=24.0, h=40.0, w=12.0, p=1012.0, n=0.42, pm_on=True, pm=110.0),
    "📡 No dust sensor · Dhi Qar": dict(gov="Dhi Qar", d=date(2026, 7, 10), t=44.0, h=15.0, w=36.0, p=1004.0, n=0.09, pm_on=False, pm=500.0),
    "🌫️ Uncertain day · Baghdad": dict(gov="Baghdad", d=date(2026, 4, 25), t=37.0, h=27.0, w=24.0, p=1007.0, n=0.24, pm_on=False, pm=310.0),
}
DEFAULT_PRESET = "🌫️ Uncertain day · Baghdad"


def apply_preset(name: str) -> None:
    """Callback: copy a preset into the widgets' session state."""
    p = PRESETS[name]
    st.session_state.update({
        "in_gov": p["gov"], "in_date": p["d"], "in_t": p["t"], "in_h": p["h"], "in_w": p["w"],
        "in_p": p["p"], "in_n": p["n"], "in_pm_on": p["pm_on"], "in_pm": p["pm"],
    })


if "in_gov" not in st.session_state:
    apply_preset(DEFAULT_PRESET)

with tabs[1]:
    section("Live dust-storm prediction",
            "Move the sliders — the prediction updates instantly. Start from a scenario or build your own.")
    preset_cols = st.columns(len(PRESETS))
    for col, name in zip(preset_cols, PRESETS):
        col.button(name, on_click=apply_preset, args=(name,), key=f"preset_{name}", **_stretch(st.button))

    form_col, result_col = st.columns([1, 1.25], gap="large")
    with form_col:
        st.markdown('<div class="group-title">📍 Place & time</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.selectbox("Governorate", dp.GOVERNORATES, key="in_gov")
        c2.date_input("Date", key="in_date", min_value=date(2020, 1, 1), max_value=date(2030, 12, 31))

        st.markdown('<div class="group-title">🌡️ Weather</div>', unsafe_allow_html=True)
        st.slider("Max temperature (°C)", -5.0, 60.0, step=0.5, key="in_t")
        st.slider("Relative humidity (%)", 0.0, 100.0, step=0.5, key="in_h")
        st.slider("Surface wind speed (km/h)", 0.0, 120.0, step=0.5, key="in_w")
        st.slider("Surface pressure (hPa)", 985.0, 1030.0, step=0.5, key="in_p")

        st.markdown('<div class="group-title">🌱 Land & air</div>', unsafe_allow_html=True)
        st.slider("Vegetation index — NDVI (0 = barren, 1 = dense)", 0.0, 1.0, step=0.01, key="in_n")
        pm_on = st.toggle("PM10 dust sensor reading available", key="in_pm_on")
        st.slider("PM10 concentration (µg/m³)", 0.0, 1500.0, step=5.0, key="in_pm", disabled=not pm_on)

    ss = st.session_state
    live = dp.single_record(
        ss.in_gov, ss.in_date, ss.in_t, ss.in_h, ss.in_w, ss.in_p, ss.in_n,
        ss.in_pm if ss.in_pm_on else None,
    )
    pred = dp.predict_frame(res.final_model, live).iloc[0]
    ew_prob = float(dp.predict_frame(res.early_warning, live)["Storm_Probability"].iloc[0])
    prob = float(pred["Storm_Probability"])
    is_storm = prob >= 0.5
    used = pred.get("Model_Used", "Detector")

    with result_col:
        if is_storm:
            verdict_html = (
                '<div class="verdict storm"><div class="big">⚠️ Dust storm likely</div>'
                f'<div class="small">Estimated probability <b>{prob:.0%}</b> — consider health advisories, '
                'flight and road-traffic precautions.</div>'
            )
        else:
            verdict_html = (
                '<div class="verdict clear"><div class="big">✅ Normal conditions</div>'
                f'<div class="small">Estimated storm probability <b>{prob:.0%}</b> — no dust wave expected.</div>'
            )
        route_text = ("PM10 available → <b>Detector</b> model" if used == "Detector"
                      else "PM10 missing → <b>Early-warning</b> model")
        verdict_html += (f'<span class="chip">🧭 {route_text}</span>'
                         f'<span class="chip">🌦️ Weather-only forecast: {ew_prob:.0%}</span>'
                         f'<span class="chip">📍 {ss.in_gov} · {MONTHS[ss.in_date.month - 1]}</span></div>')
        st.markdown(verdict_html, unsafe_allow_html=True)

        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number=dict(suffix="%", font=dict(size=46, color="#F8FAFC")),
            title=dict(text="Dust-storm probability", font=dict(size=14, color="#94A3B8")),
            gauge=dict(
                axis=dict(range=[0, 100], tickcolor="#64748B", tickfont=dict(color="#94A3B8")),
                bar=dict(color=STORM if is_storm else CLEAR, thickness=0.28),
                bgcolor="rgba(0,0,0,0)", borderwidth=0,
                steps=[dict(range=[0, 50], color="rgba(0,168,136,0.12)"),
                       dict(range=[50, 100], color="rgba(231,102,36,0.14)")],
                threshold=dict(line=dict(color="#F8FAFC", width=3), thickness=0.8, value=50),
            ),
        ))
        show_chart(style(gauge, height=250, legend=False))

        # --- Profile: where does this day sit between a typical calm and storm day?
        feats = ["Wind_Speed_kmh", "Humidity_Pct", "NDVI_Index", "Temperature_C", "Pressure_hPa", "PM10_ug_m3"]
        user_vals = {"Wind_Speed_kmh": ss.in_w, "Humidity_Pct": ss.in_h, "NDVI_Index": ss.in_n,
                     "Temperature_C": ss.in_t, "Pressure_hPa": ss.in_p,
                     "PM10_ug_m3": ss.in_pm if ss.in_pm_on else np.nan}
        med = train.groupby("Class")[feats].median()
        lo, hi = train[feats].quantile(0.02), train[feats].quantile(0.98)
        scale = lambda f, v: float(np.clip((v - lo[f]) / (hi[f] - lo[f]), -0.05, 1.05))
        labels = [dp.FEATURE_LABELS[f] for f in feats]
        prof = go.Figure()
        for f, lab in zip(feats, labels):
            prof.add_trace(go.Scatter(x=[scale(f, med.loc["No storm", f]), scale(f, med.loc["Storm", f])],
                                      y=[lab, lab], mode="lines", line=dict(color="#334155", width=6),
                                      hoverinfo="skip", showlegend=False))
        prof.add_trace(go.Scatter(
            x=[scale(f, med.loc["No storm", f]) for f in feats], y=labels, mode="markers", name="Typical calm day",
            marker=dict(color=CLEAR, size=13, line=dict(color="#0B1220", width=2)),
            customdata=[med.loc["No storm", f] for f in feats], hovertemplate="%{y}<br>calm median: %{customdata:.2f}<extra></extra>"))
        prof.add_trace(go.Scatter(
            x=[scale(f, med.loc["Storm", f]) for f in feats], y=labels, mode="markers", name="Typical storm day",
            marker=dict(color=STORM, size=13, line=dict(color="#0B1220", width=2)),
            customdata=[med.loc["Storm", f] for f in feats], hovertemplate="%{y}<br>storm median: %{customdata:.2f}<extra></extra>"))
        shown = [f for f in feats if not np.isnan(user_vals[f])]
        prof.add_trace(go.Scatter(
            x=[scale(f, user_vals[f]) for f in shown], y=[dp.FEATURE_LABELS[f] for f in shown],
            mode="markers", name="Your input",
            marker=dict(symbol="diamond", color="#F8FAFC", size=15, line=dict(color="#0B1220", width=2)),
            customdata=[user_vals[f] for f in shown], hovertemplate="%{y}<br>your value: %{customdata:.2f}<extra></extra>"))
        prof.update_xaxes(range=[-0.08, 1.08], showticklabels=False, title="low  ←  relative level  →  high")
        prof.update_layout(title="How does this day compare with typical calm vs storm days?")
        show_chart(style(prof, height=330))

    # --- What-if curve -----------------------------------------------------
    section("What-if analysis", "Hold everything else fixed and sweep one indicator — how does the storm risk respond?")
    wi1, wi2 = st.columns([1, 3])
    sweep_ranges = {"Wind_Speed_kmh": (0, 80), "Humidity_Pct": (0, 80), "NDVI_Index": (0, 0.6),
                    "Temperature_C": (10, 58), "Pressure_hPa": (990, 1025), "PM10_ug_m3": (0, 1200)}
    with wi1:
        sweep_feat = st.radio("Indicator to vary", list(sweep_ranges), format_func=lambda f: dp.FEATURE_LABELS[f], key="sweep")
        insight("The vertical line marks your current value. The model's answer flips where the curve crosses 50 %.", teal=True)
    with wi2:
        a, b = sweep_ranges[sweep_feat]
        grid = np.linspace(a, b, 60)
        sweep = pd.concat([live] * len(grid), ignore_index=True)
        sweep[sweep_feat] = grid
        curve = dp.predict_frame(res.final_model, sweep)["Storm_Probability"].to_numpy()
        current = user_vals[sweep_feat]
        wfig = go.Figure()
        wfig.add_hrect(y0=50, y1=100, fillcolor="rgba(231,102,36,0.07)", line_width=0)
        wfig.add_trace(go.Scatter(x=grid, y=curve * 100, mode="lines", line=dict(color=STORM, width=3, shape="spline"),
                                  name="Storm probability", hovertemplate="%{x:.2f} → %{y:.0f}%<extra></extra>"))
        wfig.add_hline(y=50, line=dict(color="#64748B", dash="dot", width=1))
        if not np.isnan(current):
            wfig.add_vline(x=current, line=dict(color="#F8FAFC", width=1.5, dash="dash"))
        wfig.update_yaxes(range=[-3, 103], title="storm probability (%)")
        wfig.update_xaxes(title=dp.FEATURE_LABELS[sweep_feat])
        show_chart(style(wfig, height=320, legend=False))
        if ss.in_pm_on and sweep_feat != "PM10_ug_m3":
            st.caption("With a PM10 reading the detector relies almost entirely on PM10, so other indicators barely "
                       "move the curve. Switch the PM10 sensor off to watch the weather-only early-warning model react.")
        if sweep_feat == "PM10_ug_m3" and not ss.in_pm_on:
            st.caption("PM10 is switched off above, so this curve shows what the detector would say *if* a reading of each value existed.")


# ===========================================================================
# TAB 3 — Data cleaning
# ===========================================================================
with tabs[2]:
    kpis([
        ("Raw → clean rows", f"{report.rows_in} → {report.rows_out}", "training file", NEUTRAL_BAR),
        ("Duplicates removed", f"{report.duplicates_removed}", "exact copies (train only)", STORM),
        ("Spellings unified", f"{report.governorate_rows_fixed}", f"{train_raw['Governorate'].nunique()} variants → 5 names", STORM),
        ("Impossible values", f"{report.total_outliers}", "set to NaN, then imputed", STORM),
        ("Values imputed", f"{sum(report.missing_after.values())}", "median, inside the pipeline", CLEAR),
    ])

    section("1 · Unifying governorate names",
            "Case, trailing spaces, underscores and Arabic script all collapse into five canonical names.")
    raw_g = train_raw["Governorate"].astype(str)
    flows = (pd.DataFrame({"raw": raw_g.map(lambda s: s.replace(" ", "␣") if s != s.strip() else s),
                           "clean": train_raw["Governorate"].map(dp.normalize_governorate)})
             .value_counts().reset_index(name="n"))
    raw_nodes = list(flows["raw"].unique())
    clean_nodes = dp.GOVERNORATES
    nodes = raw_nodes + clean_nodes
    idx = {n: i for i, n in enumerate(raw_nodes)}
    cidx = {n: len(raw_nodes) + i for i, n in enumerate(clean_nodes)}
    canonical_set = set(dp.GOVERNORATES)
    sankey = go.Figure(go.Sankey(
        arrangement="snap",
        node=dict(
            label=nodes, pad=6, thickness=14,
            color=[("#475569" if n in canonical_set else STORM) for n in raw_nodes] + [CLEAR] * len(clean_nodes),
            line=dict(color="#0B1220", width=1),
        ),
        link=dict(
            source=[idx[r] for r in flows["raw"]],
            target=[cidx[c] for c in flows["clean"]],
            value=flows["n"].tolist(),
            color=["rgba(148,163,184,0.18)" if r in canonical_set else "rgba(231,102,36,0.35)" for r in flows["raw"]],
        ),
    ))
    sankey.update_layout(title="Raw spelling (left, orange = needed fixing)  →  canonical governorate (right)")
    show_chart(style(sankey, height=560, legend=False))

    section("2 · Physically impossible values",
            "A humidity of 250 % or a 620 km/h surface wind cannot be real. Values outside these ranges become missing.")
    lim_rows = []
    for col, (low, high) in dp.PHYSICAL_LIMITS.items():
        lim_rows.append({"Column": dp.FEATURE_LABELS[col], "Allowed range": f"{low:g} … {high:g}",
                         "Train fixes": report.outliers[col],
                         "Examples found": ", ".join(f"{v:g}" for v in report.outlier_examples[col]) or "—"})
    oc1, oc2 = st.columns([1, 1.4], gap="large")
    with oc1:
        show_table(pd.DataFrame(lim_rows))
        insight("Outliers are treated as <b>missing</b>, not deleted — the rest of the row is still valuable.")
    with oc2:
        out_col = st.selectbox("Inspect a column", ["Temperature_C", "Humidity_Pct", "Wind_Speed_kmh"],
                               format_func=lambda c: dp.FEATURE_LABELS[c], key="outcol")
        low, high = dp.PHYSICAL_LIMITS[out_col]
        vals = train_raw[out_col].dropna()
        bad = ~vals.between(low, high)
        ofig = go.Figure()
        ofig.add_hrect(y0=low, y1=high, fillcolor="rgba(0,168,136,0.08)", line_width=0)
        ofig.add_trace(go.Scatter(x=vals.index[~bad], y=vals[~bad], mode="markers", name="plausible",
                                  marker=dict(color="#64748B", size=6, opacity=0.6)))
        ofig.add_trace(go.Scatter(x=vals.index[bad], y=vals[bad], mode="markers", name="impossible → NaN",
                                  marker=dict(color=STORM, size=12, line=dict(color="#0B1220", width=2))))
        ofig.update_xaxes(title="row in raw file")
        ofig.update_yaxes(title=dp.FEATURE_LABELS[out_col])
        show_chart(style(ofig, height=330))

    section("3 · Missing values", "Counted before and after outliers were converted. All are imputed with the training median inside the model pipeline.")
    miss = pd.DataFrame({"Column": [dp.FEATURE_LABELS[c] for c in report.missing_before],
                         "Raw file": list(report.missing_before.values()),
                         "After outlier → NaN": list(report.missing_after.values())})
    mfig = go.Figure()
    mfig.add_trace(go.Bar(y=miss["Column"], x=miss["Raw file"], orientation="h", name="Raw file",
                          marker=dict(color="#475569", cornerradius=4)))
    mfig.add_trace(go.Bar(y=miss["Column"], x=miss["After outlier → NaN"], orientation="h", name="After outlier → NaN",
                          marker=dict(color=STORM, cornerradius=4), text=miss["After outlier → NaN"], textposition="outside"))
    mfig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
    mfig.update_xaxes(title="rows")
    show_chart(style(mfig, height=320))

    section("4 · Before vs after", "Pick a view to inspect the data itself.")
    view = st.radio("Dataset", ["Raw (as delivered)", "Cleaned"], horizontal=True, key="view_clean")
    if view.startswith("Raw"):
        show_table(train_raw, height=360)
    else:
        show_table(res.train_clean.drop(columns=["Month_sin", "Month_cos"]), height=360)


# ===========================================================================
# TAB 4 — Insights (EDA)
# ===========================================================================
with tabs[3]:
    section("PM10 — the decisive signal",
            "Every record above ≈ 300 µg/m³ is a storm, every record below is not.")
    hfig = px.histogram(train.dropna(subset=["PM10_ug_m3"]), x="PM10_ug_m3", color="Class", nbins=48,
                        color_discrete_map=CLASS_COLORS, barmode="overlay", opacity=0.9,
                        labels={"PM10_ug_m3": "PM10 (µg/m³)", "Class": ""})
    hfig.add_vline(x=300, line=dict(color="#F8FAFC", dash="dash", width=1.5),
                   annotation_text="≈ 300 µg/m³", annotation_font_color="#F8FAFC")
    hfig.update_traces(marker_line=dict(color="#0B1220", width=1))
    hfig.update_yaxes(title="records")
    show_chart(style(hfig, height=330))
    pmv = train.dropna(subset=["PM10_ug_m3"])
    insight(f"Highest PM10 on a calm day: <b>{pmv.loc[pmv[dp.TARGET] == 0, 'PM10_ug_m3'].max():.0f}</b> µg/m³ · "
            f"lowest on a storm day: <b>{pmv.loc[pmv[dp.TARGET] == 1, 'PM10_ug_m3'].min():.0f}</b> µg/m³. "
            f"The real challenge is the <b>{int(train['PM10_ug_m3'].isna().sum())}</b> records where PM10 is missing.")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        section("Seasonality", "Share of storm days per month.")
        by_m = train.groupby("Month")[dp.TARGET].agg(["mean", "size"]).reindex(range(1, 13)).reset_index()
        mf = go.Figure(go.Bar(
            x=[MONTHS[int(m) - 1] for m in by_m["Month"]], y=by_m["mean"] * 100,
            marker=dict(color=by_m["mean"], colorscale=SEQ_SCALE, cmin=0, cmax=1, cornerradius=4),
            customdata=by_m["size"], hovertemplate="%{x}: %{y:.0f}% storms (%{customdata} records)<extra></extra>"))
        mf.update_yaxes(title="storm days (%)", range=[0, 100])
        show_chart(style(mf, height=320, legend=False))
        insight("Risk climbs from <b>April</b> and stays high through <b>October</b> — the <i>Shamal</i> wind season.")
    with c2:
        section("Vegetation vs wind", "Each dot is a day. Storms cluster where wind is strong and vegetation is sparse.")
        sc = px.scatter(train.dropna(subset=["NDVI_Index", "Wind_Speed_kmh"]), x="NDVI_Index", y="Wind_Speed_kmh",
                        color="Class", color_discrete_map=CLASS_COLORS, opacity=0.85,
                        hover_data=["Governorate", "PM10_ug_m3"],
                        labels={"NDVI_Index": "Vegetation (NDVI)", "Wind_Speed_kmh": "Wind speed (km/h)", "Class": ""})
        sc.update_traces(marker=dict(size=8, line=dict(color="#0B1220", width=1)))
        show_chart(style(sc, height=320))
        insight("Low NDVI = bare, loose soil. Vegetation loss directly raises dust risk — the link this track is about.", teal=True)

    section("Explore any indicator", "Distribution on storm vs calm days.")
    e1, e2 = st.columns([1, 3])
    with e1:
        feat = st.selectbox("Indicator", dp.NUMERIC_COLS, index=2, format_func=lambda c: dp.FEATURE_LABELS[c], key="eda_feat")
        split_gov = st.toggle("Split by governorate", value=False, key="eda_split")
        med = train.groupby("Class")[feat].median()
        st.markdown(
            f'<div class="panel"><p>Median on calm days: <b style="color:{CLEAR}">{med.get("No storm", np.nan):.2f}</b><br>'
            f'Median on storm days: <b style="color:{STORM}">{med.get("Storm", np.nan):.2f}</b></p></div>',
            unsafe_allow_html=True)
    with e2:
        vf = px.box(train.dropna(subset=[feat]), x="Governorate" if split_gov else "Class", y=feat, color="Class",
                    color_discrete_map=CLASS_COLORS, points="outliers",
                    category_orders={"Governorate": dp.GOVERNORATES, "Class": ["No storm", "Storm"]},
                    labels={feat: dp.FEATURE_LABELS[feat], "Class": ""})
        show_chart(style(vf, height=360))

    section("Correlation matrix", "How the cleaned indicators move together (Pearson r).")
    corr_cols = dp.NUMERIC_COLS + [dp.TARGET]
    corr = train[corr_cols].corr()
    names = [dp.FEATURE_LABELS.get(c, "Dust storm") for c in corr_cols]
    cf = go.Figure(go.Heatmap(z=corr.values, x=names, y=names, zmin=-1, zmax=1, colorscale="BrBG_r",
                              text=np.round(corr.values, 2), texttemplate="%{text}", textfont=dict(size=12),
                              colorbar=dict(thickness=10), hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>",
                              xgap=2, ygap=2))
    cf.update_yaxes(autorange="reversed")
    show_chart(style(cf, height=460, legend=False))


# ===========================================================================
# TAB 5 — Model lab
# ===========================================================================
with tabs[4]:
    section("Model leaderboard",
            "5-fold stratified cross-validation on 80 % of the data (selection metric: F1), then one honest test on the untouched 20 % validation split.")
    lb = res.leaderboard.copy()
    lb.insert(0, "Rank", ["🥇", "🥈", "🥉"] + [""] * (len(lb) - 3))
    col_cfg = {
        "CV_F1_mean": st.column_config.ProgressColumn("CV F1", min_value=0.8, max_value=1.0, format="%.3f"),
        "CV_F1_std": st.column_config.NumberColumn("± std", format="%.3f"),
        "CV_Accuracy_mean": st.column_config.NumberColumn("CV accuracy", format="%.3f"),
        "CV_Acc_PM10_missing": st.column_config.ProgressColumn("Acc. when PM10 missing", min_value=0.0, max_value=1.0, format="%.2f"),
        "Val_Accuracy": st.column_config.NumberColumn("Val accuracy", format="%.3f"),
        "Val_F1": st.column_config.NumberColumn("Val F1", format="%.3f"),
        "Val_Precision": st.column_config.NumberColumn("Val precision", format="%.3f"),
        "Val_Recall": st.column_config.NumberColumn("Val recall", format="%.3f"),
        "Val_ROC_AUC": st.column_config.NumberColumn("Val ROC-AUC", format="%.3f"),
    }
    show_table(lb, column_config=col_cfg)

    g1, g2 = st.columns(2, gap="large")
    order = res.leaderboard.sort_values("CV_F1_mean")["Model"].tolist()
    bar_colors = [STORM if m == res.best_name else NEUTRAL_BAR for m in order]
    lbi = res.leaderboard.set_index("Model").loc[order]
    with g1:
        f1fig = go.Figure(go.Bar(
            y=order, x=lbi["CV_F1_mean"], orientation="h",
            error_x=dict(type="data", array=lbi["CV_F1_std"], color="#94A3B8", thickness=1.2),
            marker=dict(color=bar_colors, cornerradius=4),
            text=[f"{v:.3f}" for v in lbi["CV_F1_mean"]], textposition="inside", insidetextanchor="start",
            textfont=dict(color="#F8FAFC")))
        f1fig.update_xaxes(range=[0.85, 1.01], title="cross-validated F1")
        f1fig.update_layout(title="Overall: F1 (mean ± std over 5 folds)")
        show_chart(style(f1fig, height=330, legend=False))
    with g2:
        mfig2 = go.Figure(go.Bar(
            y=order, x=lbi["CV_Acc_PM10_missing"] * 100, orientation="h",
            marker=dict(color=bar_colors, cornerradius=4),
            text=[f"{v:.0%}" for v in lbi["CV_Acc_PM10_missing"]], textposition="outside"))
        mfig2.update_xaxes(range=[0, 110], title="accuracy (%)")
        mfig2.update_layout(title="Hard cases: accuracy when PM10 is missing")
        show_chart(style(mfig2, height=330, legend=False))

    section("Why a hybrid model?", "")
    st.markdown(
        f"""
<div class="flow">
  <div class="node"><b>📥 New record</b>governorate, date, weather, NDVI, PM10 (maybe missing)</div>
  <div class="arrow">→</div>
  <div class="node"><b>🧹 Same cleaning</b>names unified · impossible values → NaN · season features</div>
  <div class="arrow">→</div>
  <div class="node"><b>❓ PM10 available?</b>route the record to the right specialist</div>
  <div class="arrow">→</div>
  <div class="node det"><b style="color:{STORM}">✅ yes → Detector</b>Gradient Boosting on all features (PM10 is decisive)</div>
  <div class="node ew"><b style="color:{CLEAR}">❌ no → Early-warning</b>Random Forest trained without PM10 (wind, humidity, NDVI, season, place)</div>
</div>
""",
        unsafe_allow_html=True,
    )
    insight("A single model leans on PM10. When PM10 is missing it receives the median (~490 µg/m³, storm-level) and "
            "over-predicts storms — Random Forest and Gradient Boosting are right only ~59 % of the time on those rows. "
            "The early-warning specialist never saw PM10, so it learned the weather and vegetation patterns instead: "
            f"<b>{lbi.loc[res.best_name, 'CV_Acc_PM10_missing']:.0%}</b> on the same rows.")

    m1, m2 = st.columns(2, gap="large")
    with m1:
        cm_model = st.selectbox("Confusion matrix for", res.leaderboard["Model"].tolist(), key="cm_model")
        cm = res.confusion[cm_model]
        cmfig = go.Figure(go.Heatmap(
            z=cm, x=["Pred: no storm", "Pred: storm"], y=["True: no storm", "True: storm"],
            colorscale=[[0, "#131C2E"], [1, STORM]], showscale=False, text=cm, texttemplate="%{text}",
            textfont=dict(size=28, color="#F8FAFC"), xgap=4, ygap=4,
            hovertemplate="%{y} · %{x}: %{z}<extra></extra>"))
        cmfig.update_yaxes(autorange="reversed")
        cmfig.update_layout(title=f"Validation set (n = {cm.sum()})")
        show_chart(style(cmfig, height=340, legend=False))
    with m2:
        st.markdown("<div style='height:70px'></div>", unsafe_allow_html=True)
        roc = go.Figure()
        roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#475569", dash="dot"),
                                 showlegend=False, hoverinfo="skip"))
        for name in order[::-1]:
            fpr, tpr, _ = roc_curve(res.y_val, res.val_predictions[name])
            auc = res.leaderboard.set_index("Model").loc[name, "Val_ROC_AUC"]
            roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} ({auc:.3f})",
                                     line=dict(width=3 if name == res.best_name else 1.6,
                                               color=STORM if name == res.best_name else None)))
        roc.update_xaxes(title="false-positive rate", range=[-0.02, 1.02])
        roc.update_yaxes(title="true-positive rate", range=[-0.02, 1.02])
        roc.update_layout(title="ROC curves (validation)", legend=dict(orientation="v", x=0.98, xanchor="right", y=0.05, yanchor="bottom"))
        roc.update_layout(colorway=["#94A3B8", "#64748B", "#38BDF8", "#A78BFA"])
        show_chart(style(roc, height=340))

    section("What drives the predictions?",
            "Permutation importance on the validation set: how much F1 drops when one input is randomly shuffled.")
    i1, i2 = st.columns(2, gap="large")
    for col, model_name, colr in [(i1, "Final model", STORM), (i2, "Early-warning (no PM10)", CLEAR)]:
        d = res.importance[res.importance["Model"] == model_name].sort_values("Importance")
        ifig = go.Figure(go.Bar(y=d["Feature"], x=d["Importance"], orientation="h",
                                error_x=dict(type="data", array=d["Std"], color="#94A3B8", thickness=1),
                                marker=dict(color=colr, cornerradius=4)))
        ifig.update_layout(title=model_name)
        ifig.update_xaxes(title="F1 drop when shuffled")
        with col:
            show_chart(style(ifig, height=340, legend=False))
    ew = res.early_warning_metrics
    kpis([
        ("Early-warning accuracy", f"{ew['Accuracy']:.0%}", "validation, no PM10 used", CLEAR),
        ("Early-warning F1", f"{ew['F1']:.3f}", "storm class", CLEAR),
        ("Early-warning recall", f"{ew['Recall']:.0%}", "of real storms caught", CLEAR),
        ("Early-warning ROC-AUC", f"{ew['ROC_AUC']:.3f}", "ranking quality", CLEAR),
    ])
    insight("Even with no dust measurement at all, wind, humidity, location and season predict storms "
            "with F1 ≈ 0.90 — useful for warnings issued <i>before</i> dust reaches the sensors.", teal=True)


# ===========================================================================
# TAB 6 — Batch prediction & submission
# ===========================================================================
REQUIRED = [dp.ID_COL, "Date", "Governorate"] + dp.NUMERIC_COLS

with tabs[5]:
    section("Score a whole file",
            "Uses the official test file by default, or upload your own CSV with the same columns.")
    up = st.file_uploader("Upload a CSV (optional)", type=["csv"], key="upload")
    if up is not None:
        try:
            batch_raw = pd.read_csv(up)
            source = f"uploaded file · {up.name}"
        except Exception as exc:  # malformed upload
            st.error(f"Could not read that file: {exc}")
            batch_raw, source = test_raw, "official test file (iraq_dust_test.csv)"
    else:
        batch_raw, source = test_raw, "official test file (iraq_dust_test.csv)"

    missing_cols = [c for c in REQUIRED if c not in batch_raw.columns]
    if missing_cols:
        st.error("The file is missing required columns: " + ", ".join(missing_cols))
    else:
        scored = dp.predict_frame(res.final_model, batch_raw)
        scored[dp.ID_COL] = batch_raw[dp.ID_COL].values
        submission = pd.DataFrame({dp.ID_COL: batch_raw[dp.ID_COL].values,
                                   dp.TARGET: scored[dp.TARGET].astype(int).values})

        n_storm = int(submission[dp.TARGET].sum())
        kpis([
            ("Records scored", f"{len(submission)}", source, NEUTRAL_BAR),
            ("Predicted storms", f"{n_storm}", f"{n_storm / max(len(submission), 1):.0%} of records", STORM),
            ("Predicted calm", f"{len(submission) - n_storm}", "normal conditions", CLEAR),
            ("Early-warning used",
             f"{int(scored['Model_Used'].eq('Early-warning').sum()) if 'Model_Used' in scored else 0}",
             "records without PM10", CLEAR),
        ])

        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Download submission_track1.csv", submission.to_csv(index=False).encode("utf-8"),
                           file_name="submission_track1.csv", mime="text/csv", type="primary",
                           **_stretch(st.download_button))
        d2.download_button("⬇️ Download detailed predictions", scored.drop(columns=["Month_sin", "Month_cos"]).to_csv(index=False).encode("utf-8"),
                           file_name="detailed_predictions.csv", mime="text/csv", **_stretch(st.download_button))

        b1, b2 = st.columns([1.6, 1], gap="large")
        with b1:
            filt = st.segmented_control("Show", ["All", "Storms", "Calm", "Early-warning"], default="All", key="batch_filter") \
                if hasattr(st, "segmented_control") else st.radio("Show", ["All", "Storms", "Calm", "Early-warning"], horizontal=True, key="batch_filter")
            view_df = scored.copy()
            if filt == "Storms":
                view_df = view_df[view_df[dp.TARGET] == 1]
            elif filt == "Calm":
                view_df = view_df[view_df[dp.TARGET] == 0]
            elif filt == "Early-warning" and "Model_Used" in view_df:
                view_df = view_df[view_df["Model_Used"] == "Early-warning"]
            view_df["Prediction"] = np.where(view_df[dp.TARGET] == 1, "🌪️ Storm", "☀️ Calm")
            cols = [dp.ID_COL, "Date", "Governorate", "Prediction", "Storm_Probability", "Model_Used",
                    "Temperature_C", "Humidity_Pct", "Wind_Speed_kmh", "NDVI_Index", "PM10_ug_m3"]
            cols = [c for c in cols if c in view_df.columns]
            show_table(view_df[cols], height=420, column_config={
                "Storm_Probability": st.column_config.ProgressColumn("Storm probability", min_value=0.0, max_value=1.0, format="%.2f"),
                "Date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
            })
        with b2:
            bg = scored.groupby(["Governorate", dp.TARGET]).size().unstack(fill_value=0).reindex(columns=[0, 1], fill_value=0)
            bfig = go.Figure()
            bfig.add_trace(go.Bar(y=bg.index, x=bg[0], orientation="h", name="Calm", marker=dict(color=CLEAR)))
            bfig.add_trace(go.Bar(y=bg.index, x=bg[1], orientation="h", name="Storm", marker=dict(color=STORM)))
            bfig.update_layout(barmode="stack", title="Predictions by governorate", bargap=0.35)
            bfig.update_traces(marker_line=dict(color="#0B1220", width=2))
            show_chart(style(bfig, height=420))

        with st.expander("ℹ️ Submission format checks"):
            checks = {
                "Exactly two columns: Record_ID, Dust_Storm": list(submission.columns) == [dp.ID_COL, dp.TARGET],
                "One prediction per input row": len(submission) == len(batch_raw),
                "Labels are 0/1 only": set(submission[dp.TARGET].unique()) <= {0, 1},
                "Record IDs preserved in original order": submission[dp.ID_COL].tolist() == batch_raw[dp.ID_COL].tolist(),
            }
            for label, ok in checks.items():
                st.markdown(f"{'✅' if ok else '❌'} {label}")


# ---------------------------------------------------------------------------
# Sidebar & footer
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🌪️ About this project")
    st.markdown(
        f"**Team:** {TEAM_NAME}  \n"
        "**Hackathon:** Data & AI Hackathon — Track 1  \n"
        "**Host:** University of Baghdad, College of AI · Ministry of Youth & Sports"
    )
    st.markdown(f"[📂 Source code on GitHub]({GITHUB_URL})")
    st.divider()
    st.markdown(f"**Final model:** {res.best_name}")
    st.markdown(f"**CV F1:** {best['CV_F1_mean']:.3f}  \n**Validation accuracy:** {best['Val_Accuracy']:.0%}")

st.markdown(
    f'<div class="footer">Built with scikit-learn, Plotly & Streamlit · {TEAM_NAME} · '
    'Data & AI Hackathon — Track 1 (Environment & Climate Sustainability)</div>',
    unsafe_allow_html=True,
)
