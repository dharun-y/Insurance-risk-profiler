"""
╔══════════════════════════════════════════════════════════════════════════╗
║        Live Dynamic Insurance Premium Risk Profiler                      ║
║        Enterprise InsurTech AI Application — Powered by ML + Weather     ║
╚══════════════════════════════════════════════════════════════════════════╝

Production-grade InsurTech Dashboard featuring:
  1. Synthetic Dataset Generator (Privacy-compliant, GDPR/CCPA compatible)
  2. In-Memory RandomForestRegressor with Actuarial Validation
  3. Live OpenWeatherMap REST Ingestion + Offline Scenario Simulator
  4. Real-time Multi-Factor Risk Breakdown & Dynamic Underwriting Quoter
  5. Underwriting Decision & Policy Binding Recommendation Engine
  6. Portfolio Underwriter, Custom CSV Uploader & Batch Scoring Suite
  7. ML Governance, Explainability & Feature Attribution
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import io
import os
import datetime

from core.config import RISK_BANDS, WEATHER_PRESETS, OWM_API_KEY
from core.model import InsuranceRiskModel
from core.weather import fetch_live_weather, get_simulated_weather
from core.pricing import (
    get_risk_band,
    calculate_premium,
    get_underwriting_decision,
    generate_policy_quote,
    decompose_risk_factors,
)
from core.synthetic_data import generate_synthetic_dataset

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Dynamic Insurance Risk Profiler | InsurTech AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS — Glassmorphism Theme
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
  }
  .stApp {
    background: linear-gradient(135deg, #090d16 0%, #0f172a 50%, #0a0f1d 100%);
    color: #e2e8f0;
  }

  /* ── Chrome Cleanup ────────────────────────────────────── */
  #MainMenu, footer, header { visibility: hidden; }

  /* ── Hero Banner ──────────────────────────────────────── */
  .hero-banner {
    background: linear-gradient(120deg, #131b2e 0%, #0f172a 45%, #1e1b4b 100%);
    border: 1px solid rgba(99,102,241,0.25);
    border-radius: 20px;
    padding: 2.2rem 2.8rem;
    margin-bottom: 1.8rem;
    position: relative;
    overflow: hidden;
    box-shadow: 0 10px 30px rgba(0,0,0,0.3);
  }
  .hero-banner::before {
    content: '';
    position: absolute;
    top: -40%;
    right: -15%;
    width: 480px;
    height: 480px;
    background: radial-gradient(circle, rgba(99,102,241,0.15) 0%, transparent 70%);
    pointer-events: none;
  }
  .hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(99,102,241,0.18);
    border: 1px solid rgba(99,102,241,0.45);
    color: #a5b4fc;
    border-radius: 30px;
    padding: 0.25rem 0.95rem;
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 0.8rem;
  }
  .hero-title {
    font-size: 2.3rem;
    font-weight: 800;
    background: linear-gradient(90deg, #818cf8, #c084fc, #67e8f9);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 0.4rem 0;
    line-height: 1.2;
  }
  .hero-sub {
    font-size: 0.98rem;
    color: #94a3b8;
    max-width: 850px;
    margin: 0;
    line-height: 1.5;
  }

  /* ── Glass Containers ─────────────────────────────────── */
  .glass-card {
    background: rgba(255,255,255,0.035);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    padding: 1.4rem;
    backdrop-filter: blur(12px);
    transition: all 0.25s ease;
    margin-bottom: 1rem;
  }
  .glass-card:hover {
    border-color: rgba(99,102,241,0.35);
  }

  /* ── Metric Box ───────────────────────────────────────── */
  .metric-card {
    background: linear-gradient(135deg, rgba(255,255,255,0.04), rgba(255,255,255,0.015));
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 1rem 1.2rem;
    text-align: center;
    transition: all 0.25s ease;
    height: 100%;
  }
  .metric-card:hover {
    border-color: rgba(129,140,248,0.45);
    transform: translateY(-2px);
  }
  .metric-icon { font-size: 1.7rem; margin-bottom: 0.3rem; }
  .metric-label {
    font-size: 0.72rem;
    color: #94a3b8;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 0.2rem;
  }
  .metric-value {
    font-size: 1.7rem;
    font-weight: 700;
    color: #f1f5f9;
    font-family: 'JetBrains Mono', monospace;
  }
  .metric-unit { font-size: 0.75rem; color: #64748b; margin-top: 0.15rem; }

  /* ── Hazard Gauge & Premium Card ──────────────────────── */
  .hazard-gauge {
    background: linear-gradient(135deg, rgba(99,102,241,0.07), rgba(192,132,252,0.05));
    border: 1px solid rgba(99,102,241,0.25);
    border-radius: 20px;
    padding: 2rem 1.5rem;
    text-align: center;
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: center;
  }
  .hazard-score {
    font-size: 4.8rem;
    font-weight: 800;
    line-height: 1;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: -2px;
  }
  .premium-card {
    background: linear-gradient(135deg, #171836 0%, #101426 100%);
    border: 2px solid rgba(99,102,241,0.35);
    border-radius: 20px;
    padding: 2rem 1.6rem;
    text-align: center;
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: center;
  }
  .premium-amount {
    font-size: 3.2rem;
    font-weight: 800;
    background: linear-gradient(90deg, #818cf8, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-family: 'JetBrains Mono', monospace;
  }

  /* ── Progress Bar ─────────────────────────────────────── */
  .progress-track {
    background: rgba(255,255,255,0.08);
    border-radius: 10px;
    height: 10px;
    overflow: hidden;
    margin: 0.6rem 0 0.3rem 0;
  }
  .progress-fill {
    height: 100%;
    border-radius: 10px;
    transition: width 0.6s ease;
  }

  /* ── Section Header ───────────────────────────────────── */
  .section-header {
    font-size: 1.02rem;
    font-weight: 700;
    color: #818cf8;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin: 1.5rem 0 0.9rem 0;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid rgba(99,102,241,0.2);
    display: flex;
    align-items: center;
    gap: 8px;
  }

  /* ── Info Rows ────────────────────────────────────────── */
  .info-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.55rem 0;
    border-bottom: 1px solid rgba(255,255,255,0.05);
    font-size: 0.88rem;
  }
  .info-row:last-child { border-bottom: none; }
  .info-key { color: #94a3b8; }
  .info-val { color: #f1f5f9; font-weight: 600; font-family: 'JetBrains Mono', monospace; }

  /* ── Risk Badge ───────────────────────────────────────── */
  .risk-badge {
    display: inline-block;
    border-radius: 24px;
    padding: 0.45rem 1.4rem;
    font-size: 0.95rem;
    font-weight: 700;
    letter-spacing: 0.03em;
  }

  /* ── Status Pulse Dot ─────────────────────────────────── */
  .status-dot {
    display: inline-block;
    width: 8px; height: 8px;
    border-radius: 50%;
    background: #00C851;
    margin-right: 6px;
    animation: pulse 2s infinite;
  }
  @keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.4; transform: scale(1.3); }
  }

  /* ── Decision Banner ──────────────────────────────────── */
  .decision-box {
    border-radius: 14px;
    padding: 1.2rem 1.6rem;
    margin: 1rem 0;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }

  /* ── Streamlit Tabs Styling ───────────────────────────── */
  .stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid rgba(255,255,255,0.1);
    padding-bottom: 4px;
  }
  .stTabs [data-baseweb="tab"] {
    border-radius: 8px 8px 0 0;
    font-weight: 600;
    color: #94a3b8;
    background-color: transparent;
    padding: 8px 16px;
  }
  .stTabs [aria-selected="true"] {
    color: #818cf8 !important;
    border-bottom: 2px solid #818cf8 !important;
  }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# CACHED ML MODEL INITIALIZATION
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_and_train_model():
    """Initializes and trains the RandomForest model once per session."""
    model_obj = InsuranceRiskModel()
    metrics = model_obj.train()
    return model_obj, metrics


# ─────────────────────────────────────────────────────────────────────────────
# HELPER RENDERING FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────
def render_progress_bar(value: float, color: str) -> str:
    clamped = max(0.0, min(100.0, float(value)))
    return f"""
    <div class="progress-track">
      <div class="progress-fill" style="width:{clamped}%; background: linear-gradient(90deg, {color}88, {color});"></div>
    </div>"""


def render_metric_card(icon: str, label: str, value: str, unit: str) -> str:
    return f"""
    <div class="metric-card">
      <div class="metric-icon">{icon}</div>
      <div class="metric-label">{label}</div>
      <div class="metric-value">{value}</div>
      <div class="metric-unit">{unit}</div>
    </div>"""


# ─────────────────────────────────────────────────────────────────────────────
# MAIN APPLICATION CONTROLLER
# ─────────────────────────────────────────────────────────────────────────────
def main():
    # ── Initialize ML Model ────────────────────────────────
    with st.spinner("🧠 Initializing InsurTech RandomForest Engine (200 trees)..."):
        model, metrics = load_and_train_model()

    # ═══════════════════════════════════════════════════════
    # HERO BANNER
    # ═══════════════════════════════════════════════════════
    st.markdown("""
    <div class="hero-banner">
      <div class="hero-badge"><span class="status-dot"></span> InsurTech AI · v2.5 Enterprise Edition</div>
      <h1 class="hero-title">Dynamic Insurance Risk Profiler</h1>
      <p class="hero-sub">
        Real-time parametric underwriting engine pairing Random Forest predictive ML with live atmospheric data from OpenWeatherMap.
        Features zero-PII synthetic modeling, multi-factor attribution, automated policy binding decisions, and actuarial pricing multipliers.
      </p>
    </div>
    """, unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════
    # SIDEBAR CONTROLS & UNDERWRITER INPUTS
    # ═══════════════════════════════════════════════════════
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center; padding: 0.5rem 0 1.2rem;">
          <div style="font-size:2.4rem;">🛡️</div>
          <div style="font-size:1.15rem; font-weight:800; color:#818cf8; letter-spacing:0.02em;">InsurTech Profiler</div>
          <div style="font-size:0.75rem; color:#64748b;">Dynamic Underwriting Platform</div>
        </div>
        """, unsafe_allow_html=True)

        # ── Mode Selection: Live API vs Simulation ─────────
        st.markdown('<div class="section-header">🌐 Environmental Source</div>', unsafe_allow_html=True)
        env_mode = st.radio(
            "Source Mode",
            ["Live OpenWeatherMap API", "Simulation / Scenarios"],
            label_visibility="collapsed",
            key="env_mode",
        )

        weather_data = None

        if env_mode == "Live OpenWeatherMap API":
            if "city_input" not in st.session_state:
                st.session_state.city_input = "London,UK"

            def on_quick_city(c_name):
                st.session_state.city_input = c_name
                st.session_state.trigger_fetch = True

            city_input = st.text_input(
                "City (e.g. London,UK / Tokyo,JP)",
                value=st.session_state.city_input,
                key="city_input_box",
                help="Enter city name or City,CountryCode for international cities.",
            )
            # Sync back if typed manually
            if city_input != st.session_state.city_input:
                st.session_state.city_input = city_input
                st.session_state.trigger_fetch = True

            # Quick city preset pills
            st.caption("Quick Select Cities:")
            col_c1, col_c2, col_c3 = st.columns(3)
            with col_c1:
                st.button("Tokyo", key="btn_tokyo", on_click=on_quick_city, args=("Tokyo,JP",))
            with col_c2:
                st.button("New York", key="btn_ny", on_click=on_quick_city, args=("New York,US",))
            with col_c3:
                st.button("Mumbai", key="btn_mum", on_click=on_quick_city, args=("Mumbai,IN",))

            with st.expander("🔑 API Key Override (Optional)", expanded=False):
                custom_key = st.text_input(
                    "OWM API Key (Optional Override)",
                    value="",
                    placeholder="Using server key — or paste your own",
                    type="password",
                    key="custom_api_key",
                )

            fetch_weather = st.button("⚡ Ingest Live Atmosphere", key="fetch_live_btn")

            # Persist and fetch weather state safely
            should_fetch = (
                fetch_weather
                or st.session_state.get("trigger_fetch", False)
                or ("last_weather" not in st.session_state)
                or (st.session_state.get("last_city_fetched") != st.session_state.city_input)
            )

            if should_fetch:
                st.session_state.trigger_fetch = False
                target_city = st.session_state.city_input
                st.session_state.last_city_fetched = target_city

                with st.spinner(f"Contacting OpenWeatherMap for '{target_city}'..."):
                    key_to_use = custom_key if custom_key else OWM_API_KEY
                    result = fetch_live_weather(target_city, api_key=key_to_use)
                    if result["success"]:
                        st.session_state.last_weather = result
                    else:
                        st.warning(f"⚠️ {result['error']}")
                        st.info(f"💡 Defaulting to calibrated atmospheric simulation profile for '{target_city}'.")
                        st.session_state.last_weather = get_simulated_weather("☀️ Clear & Sunny", custom_city=target_city)

            weather_data = st.session_state.get("last_weather", get_simulated_weather("☀️ Clear & Sunny"))

        else:
            preset_choice = st.selectbox(
                "Select Scenario Preset",
                list(WEATHER_PRESETS.keys()),
                key="preset_choice",
            )
            sim_city = st.text_input("Simulated Location Name", value="Zurich Alpine Region", key="sim_city")
            weather_data = get_simulated_weather(preset_choice, custom_city=sim_city)
            st.session_state.last_weather = weather_data

        st.markdown('<div class="section-header">🧑 Policyholder Profile</div>', unsafe_allow_html=True)
        driver_age = st.slider("Driver Age", 18, 80, 29, key="driver_age",
                               help="Young drivers (<25) and mature drivers (>65) exhibit actuarial variance.")
        past_accidents = st.slider("At-Fault Incidents (Past 36 mo)", 0, 7, 0, key="past_accidents",
                                   help="Prior insurance loss records heavily influence risk loading.")

        st.markdown('<div class="section-header">💵 Underwriting Base Rate</div>', unsafe_allow_html=True)
        col_cur, col_amt = st.columns([1, 2])
        with col_cur:
            currency = st.selectbox("Currency", ["₹", "$", "€", "£"], key="curr_select")
        with col_amt:
            base_premium = st.number_input(
                "Monthly Base Rate",
                min_value=100.0,
                max_value=100000.0,
                value=4500.0 if currency == "₹" else 150.0,
                step=50.0,
                key="base_rate_input",
            )

        st.markdown("---")
        st.markdown(f"""
        <div style="font-size:0.75rem; color:#64748b; line-height:1.7;">
          <div><span class="status-dot"></span> ML RandomForest Active</div>
          <div>📈 Model R² Score: <span style="color:#818cf8; font-family:'JetBrains Mono',monospace;">{metrics['r2']:.3f}</span></div>
          <div>📉 Model MAE: <span style="color:#818cf8; font-family:'JetBrains Mono',monospace;">{metrics['mae']:.2f} pts</span></div>
          <div>📊 Privacy: 100% Synthetic · Zero PII</div>
        </div>
        """, unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════
    # TABS INTERFACE
    # ═══════════════════════════════════════════════════════
    tab_risk, tab_portfolio, tab_ml, tab_docs = st.tabs([
        "🛡️ Dynamic Risk Quoter",
        "📊 Portfolio Underwriting",
        "🤖 ML Governance & Explainability",
        "📘 Actuarial Methodology",
    ])

    # ═══════════════════════════════════════════════════════
    # TAB 1: DYNAMIC RISK QUOTER
    # ═══════════════════════════════════════════════════════
    with tab_risk:
        if weather_data:
            # 1. Real-time inference
            hazard_score = model.predict(
                driver_age=float(driver_age),
                past_accidents=int(past_accidents),
                visibility=float(weather_data["visibility"]),
                wind_speed=float(weather_data["wind_speed"]),
                temperature=float(weather_data["temperature"]),
                is_raining=float(weather_data["is_raining"]),
            )

            band_name, multiplier, hcolor, hdesc = get_risk_band(hazard_score)
            adj_premium = calculate_premium(base_premium, multiplier)
            decision = get_underwriting_decision(hazard_score)

            quote = generate_policy_quote(
                base_premium=base_premium,
                hazard_score=hazard_score,
                driver_age=driver_age,
                past_accidents=past_accidents,
                weather_dict=weather_data,
                currency_symbol=currency,
            )

            # 2. Location banner
            loc_label = f"📍 {weather_data['city']}" + (f", {weather_data['country']}" if weather_data['country'] else "")
            mode_tag = "🔬 SIMULATION SCENARIO" if weather_data.get("is_simulation") else "⚡ LIVE ATMOSPHERE"
            tag_color = "#c084fc" if weather_data.get("is_simulation") else "#00C851"

            icon_url = f"https://openweathermap.org/img/wn/{weather_data['icon_code']}@2x.png"

            st.markdown(f"""
            <div class="glass-card" style="display:flex; justify-content:space-between; align-items:center; padding:1.2rem 1.8rem; margin-bottom:1.4rem;">
              <div style="display:flex; align-items:center; gap:1.2rem;">
                <img src="{icon_url}" width="64" style="filter: drop-shadow(0 2px 8px rgba(0,0,0,0.4));" onerror="this.style.display='none'"/>
                <div>
                  <div style="font-size:1.35rem; font-weight:700; color:#f1f5f9;">{loc_label}</div>
                  <div style="color:#94a3b8; font-size:0.9rem;">
                    {weather_data['condition']} · Feels like {weather_data['feels_like']}°C
                  </div>
                </div>
              </div>
              <div>
                <span style="background:{tag_color}22; border:1px solid {tag_color}55; color:{tag_color}; padding:0.35rem 0.9rem; border-radius:20px; font-size:0.75rem; font-weight:700; letter-spacing:0.06em;">
                  {mode_tag}
                </span>
              </div>
            </div>
            """, unsafe_allow_html=True)

            # 3. Weather Metrics Grid
            m1, m2, m3, m4, m5 = st.columns(5)
            with m1:
                st.markdown(render_metric_card("🌡️", "Temperature", f"{weather_data['temperature']:.1f}", "°C"), unsafe_allow_html=True)
            with m2:
                st.markdown(render_metric_card("💨", "Wind Velocity", f"{weather_data['wind_speed']:.1f}", "km/h"), unsafe_allow_html=True)
            with m3:
                vis_m = weather_data['visibility']
                v_disp = f"{vis_m/1000:.1f}" if vis_m >= 1000 else str(int(vis_m))
                v_unit = "km" if vis_m >= 1000 else "meters"
                st.markdown(render_metric_card("👁️", "Visibility", v_disp, v_unit), unsafe_allow_html=True)
            with m4:
                st.markdown(render_metric_card("💧", "Humidity", f"{weather_data['humidity']}", "% RH"), unsafe_allow_html=True)
            with m5:
                rain_label = "Precipitating 🌧️" if weather_data['is_raining'] > 0.5 else "Dry Surface ☀️"
                st.markdown(render_metric_card("🌂", "Road Condition", rain_label, "Active"), unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # 4. Core Underwriting Engine Output
            col_gauge, col_premium = st.columns([1, 1], gap="large")

            with col_gauge:
                st.markdown('<div class="section-header">🎯 Hazard Assessment Index</div>', unsafe_allow_html=True)
                st.markdown(f"""
                <div class="hazard-gauge">
                  <div style="font-size:0.75rem; color:#94a3b8; letter-spacing:0.12em; text-transform:uppercase; margin-bottom:0.4rem;">
                    Composite Underwriting Risk Score
                  </div>
                  <div class="hazard-score" style="color:{hcolor};">{hazard_score:.1f}</div>
                  <div style="font-size:0.85rem; color:#64748b; margin-bottom:1rem;">Index on calibrated scale 0 – 100</div>
                  {render_progress_bar(hazard_score, hcolor)}
                  <div style="margin-top:1.2rem;">
                    <span class="risk-badge" style="background:{hcolor}22; border:1px solid {hcolor}66; color:{hcolor};">
                      {band_name}
                    </span>
                  </div>
                  <div style="font-size:0.82rem; color:#94a3b8; margin-top:0.8rem; line-height:1.4;">
                    {hdesc}
                  </div>
                </div>
                """, unsafe_allow_html=True)

            with col_premium:
                st.markdown('<div class="section-header">💰 Actuarial Rate & Quoting</div>', unsafe_allow_html=True)
                delta = adj_premium - base_premium
                delta_sign = "+" if delta >= 0 else "-"
                st.markdown(f"""
                <div class="premium-card">
                  <div style="font-size:0.75rem; color:#94a3b8; letter-spacing:0.12em; text-transform:uppercase; margin-bottom:0.4rem;">
                    Risk-Adjusted Monthly Rate
                  </div>
                  <div class="premium-amount">{currency}{adj_premium:,.2f}</div>
                  <div style="color:#94a3b8; font-size:0.88rem; margin-top:0.3rem;">
                    Base Rate: {currency}{base_premium:,.2f} · Multiplier: <strong style="color:{hcolor}; font-family:'JetBrains Mono',monospace;">x{multiplier:.2f}</strong>
                  </div>
                  <div style="margin-top:0.8rem; padding-top:0.8rem; border-top:1px solid rgba(255,255,255,0.08);">
                    <span style="color:{hcolor}; font-weight:700; font-size:1.05rem; font-family:'JetBrains Mono',monospace;">
                      {delta_sign}{currency}{abs(delta):,.2f}/mo ({'+' if delta >= 0 else ''}{((multiplier-1)*100):.0f}% risk load)
                    </span>
                  </div>
                </div>
                """, unsafe_allow_html=True)

            # 5. Underwriting Decision & Policy Binding Banner
            st.markdown('<div class="section-header">⚖️ Underwriting Binding Decision & Policy Action</div>', unsafe_allow_html=True)
            dec_col1, dec_col2 = st.columns([1, 2])
            with dec_col1:
                st.markdown(f"""
                <div class="glass-card" style="border-left: 4px solid {hcolor}; height:100%;">
                  <div style="font-size:0.75rem; color:#94a3b8; text-transform:uppercase; font-weight:600;">Binding Status</div>
                  <div style="font-size:1.2rem; font-weight:800; color:{hcolor}; margin:0.3rem 0;">{decision['badge']}</div>
                  <div style="font-size:0.82rem; color:#cbd5e1; margin-top:0.4rem;">{decision['action']}</div>
                  <div style="margin-top:0.8rem; font-size:0.75rem; color:#64748b;">
                    Underwriting Authority: <strong style="color:#94a3b8;">{decision['authority']}</strong>
                  </div>
                </div>
                """, unsafe_allow_html=True)
            with dec_col2:
                recs_html = "".join([f"<li style='margin-bottom:0.35rem;'>{r}</li>" for r in decision['recommendations']])
                st.markdown(f"""
                <div class="glass-card" style="height:100%;">
                  <div style="font-size:0.75rem; color:#818cf8; text-transform:uppercase; font-weight:700;">Loss Mitigation & Policy Directives</div>
                  <ul style="font-size:0.85rem; color:#94a3b8; margin:0.6rem 0 0 1.2rem; padding:0; line-height:1.6;">
                    {recs_html}
                  </ul>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # 6. Multi-factor Attribution & Risk Decomposition
            st.markdown('<div class="section-header">🔬 Explainable Risk Factor Decomposition</div>', unsafe_allow_html=True)
            decomp = quote["factor_breakdown"]

            f_cols = st.columns(3)
            factors = decomp["factors"]
            for i, factor_info in enumerate(factors[:6]):
                col_idx = i % 3
                with f_cols[col_idx]:
                    pts = factor_info["points"]
                    f_color = "#ff4444" if pts > 20 else ("#ffbb33" if pts > 8 else "#00C851")
                    st.markdown(f"""
                    <div class="glass-card" style="margin-bottom:0.8rem;">
                      <div style="display:flex; justify-content:space-between; align-items:center;">
                        <span style="font-size:0.75rem; color:#94a3b8; text-transform:uppercase; font-weight:600;">{factor_info['category']}</span>
                        <span style="font-size:0.75rem; color:{f_color}; font-weight:700;">{factor_info['pct']}% of risk</span>
                      </div>
                      <div style="font-size:1.05rem; font-weight:700; color:#f1f5f9; margin:0.3rem 0;">{factor_info['factor']}</div>
                      {render_progress_bar(min(pts / 40.0 * 100, 100), f_color)}
                      <div style="font-size:0.8rem; color:#94a3b8; margin-top:0.4rem; font-family:'JetBrains Mono',monospace;">
                        Contribution: <strong style="color:{f_color};">+{pts:.1f} pts</strong>
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

            # 7. Interactive What-If Scenario Modeling
            st.markdown('<div class="section-header">⚡ Interactive What-If Scenario Modeling</div>', unsafe_allow_html=True)
            col_scen1, col_scen2 = st.columns(2)

            with col_scen1:
                st.markdown("""
                <div class="glass-card">
                  <div style="font-weight:700; color:#818cf8; margin-bottom:0.5rem;">☀️ Scenario A: Clear Weather Discount</div>
                  <div style="font-size:0.85rem; color:#94a3b8; line-height:1.5;">
                    What if atmospheric hazards are eliminated (Visibility 10km, 0 km/h wind, clear skies)?
                  </div>
                """, unsafe_allow_html=True)
                clear_hazard = model.predict(
                    driver_age=float(driver_age),
                    past_accidents=int(past_accidents),
                    visibility=10000.0,
                    wind_speed=0.0,
                    temperature=22.0,
                    is_raining=0.0,
                )
                _, c_mult, c_col, _ = get_risk_band(clear_hazard)
                c_prem = calculate_premium(base_premium, c_mult)
                c_diff = adj_premium - c_prem
                st.markdown(f"""
                  <div style="margin-top:0.8rem; padding:0.6rem; background:rgba(0,200,81,0.08); border-radius:8px; border:1px solid rgba(0,200,81,0.25);">
                    <div style="font-size:0.85rem; color:#00C851; font-weight:700;">
                      Clear Weather Premium: {currency}{c_prem:,.2f}/mo
                    </div>
                    <div style="font-size:0.75rem; color:#94a3b8;">
                      Potential atmospheric savings: <strong style="color:#00C851;">{currency}{max(0.0, c_diff):,.2f}/month</strong>
                    </div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

            with col_scen2:
                st.markdown("""
                <div class="glass-card">
                  <div style="font-weight:700; color:#818cf8; margin-bottom:0.5rem;">🎓 Scenario B: Telematics / Clean Driving Course</div>
                  <div style="font-size:0.85rem; color:#94a3b8; line-height:1.5;">
                    What if the policyholder maintains a clean record (-1 historical accident offset)?
                  </div>
                """, unsafe_allow_html=True)
                offset_acc = max(0, past_accidents - 1)
                safe_hazard = model.predict(
                    driver_age=float(driver_age),
                    past_accidents=int(offset_acc),
                    visibility=float(weather_data["visibility"]),
                    wind_speed=float(weather_data["wind_speed"]),
                    temperature=float(weather_data["temperature"]),
                    is_raining=float(weather_data["is_raining"]),
                )
                _, s_mult, s_col, _ = get_risk_band(safe_hazard)
                s_prem = calculate_premium(base_premium, s_mult)
                s_diff = adj_premium - s_prem
                st.markdown(f"""
                  <div style="margin-top:0.8rem; padding:0.6rem; background:rgba(129,140,248,0.08); border-radius:8px; border:1px solid rgba(129,140,248,0.25);">
                    <div style="font-size:0.85rem; color:#818cf8; font-weight:700;">
                      Safety Tier Premium: {currency}{s_prem:,.2f}/mo
                    </div>
                    <div style="font-size:0.75rem; color:#94a3b8;">
                      Potential behavioral savings: <strong style="color:#818cf8;">{currency}{max(0.0, s_diff):,.2f}/month</strong>
                    </div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

            # 8. Interactive Atmospheric Sensitivity Stress-Tester
            with st.expander("🧪 Real-Time Environmental Sensitivity Stress-Tester", expanded=False):
                st.caption("Interactively adjust weather variables to inspect real-time premium sensitivity:")
                st_c1, st_c2, st_c3, st_c4 = st.columns(4)
                with st_c1:
                    test_vis = st.slider("Simulated Visibility (m)", 100, 10000, int(weather_data["visibility"]), step=500, key="sim_vis_slider")
                with st_c2:
                    test_wind = st.slider("Simulated Wind (km/h)", 0, 140, int(weather_data["wind_speed"]), step=5, key="sim_wind_slider")
                with st_c3:
                    test_temp = st.slider("Simulated Temp (°C)", -25, 50, int(weather_data["temperature"]), step=1, key="sim_temp_slider")
                with st_c4:
                    test_rain = st.checkbox("Active Rain / Snow", value=bool(weather_data["is_raining"] > 0.5), key="sim_rain_box")

                stress_hazard = model.predict(
                    driver_age=float(driver_age),
                    past_accidents=int(past_accidents),
                    visibility=float(test_vis),
                    wind_speed=float(test_wind),
                    temperature=float(test_temp),
                    is_raining=1.0 if test_rain else 0.0,
                )
                st_band, st_mult, st_col, _ = get_risk_band(stress_hazard)
                st_prem = calculate_premium(base_premium, st_mult)

                st.markdown(f"""
                <div style="padding:0.8rem; background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.1); border-radius:10px; display:flex; justify-content:space-around; align-items:center;">
                  <div>Stress-Tested Hazard: <strong style="color:{st_col}; font-family:'JetBrains Mono',monospace;">{stress_hazard:.1f}/100</strong> ({st_band})</div>
                  <div>Stress Multiplier: <strong style="color:{st_col}; font-family:'JetBrains Mono',monospace;">x{st_mult:.2f}</strong></div>
                  <div>Stress Monthly Rate: <strong style="color:#f1f5f9; font-family:'JetBrains Mono',monospace;">{currency}{st_prem:,.2f}</strong></div>
                </div>
                """, unsafe_allow_html=True)

            # 9. Policy Quote Export
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="section-header">📄 Official Underwriting Quote Slip</div>', unsafe_allow_html=True)
            quote_json = json.dumps(quote, indent=2)

            col_q1, col_q2, col_q3 = st.columns([3, 1, 1])
            with col_q1:
                st.code(quote["formatted_slip"], language="yaml")
            with col_q2:
                st.download_button(
                    label="📥 Download JSON Quote",
                    data=quote_json,
                    file_name=f"{quote['quote_id']}.json",
                    mime="application/json",
                    use_container_width=True,
                )
            with col_q3:
                st.download_button(
                    label="📋 Download Policy Slip (TXT)",
                    data=quote["formatted_slip"],
                    file_name=f"{quote['quote_id']}_slip.txt",
                    mime="text/plain",
                    use_container_width=True,
                )

    # ═══════════════════════════════════════════════════════
    # TAB 2: PORTFOLIO UNDERWRITING & BATCH SCORING
    # ═══════════════════════════════════════════════════════
    with tab_portfolio:
        dataset_df = model.dataset.copy()
        total_policies = len(dataset_df)
        avg_score = dataset_df["hazard_index"].mean()

        band_labels = []
        multipliers_list = []
        for h in dataset_df["hazard_index"]:
            b_name, m, _, _ = get_risk_band(h)
            band_labels.append(b_name)
            multipliers_list.append(m)

        dataset_df["risk_tier"] = band_labels
        dataset_df["multiplier"] = multipliers_list
        dataset_df["premium"] = (dataset_df["multiplier"] * base_premium).round(2)

        high_crit_pct = (sum(dataset_df["hazard_index"] >= 50.0) / total_policies) * 100.0
        total_gwp = dataset_df["premium"].sum()

        st.markdown('<div class="section-header">📊 Enterprise Portfolio Risk Distribution & KPIs</div>', unsafe_allow_html=True)
        kp1, kp2, kp3, kp4 = st.columns(4)
        with kp1:
            st.markdown(render_metric_card("📑", "Total Policies", f"{total_policies:,}", "Active Book"), unsafe_allow_html=True)
        with kp2:
            st.markdown(render_metric_card("🎯", "Avg Hazard Index", f"{avg_score:.1f}", "Scale 0-100"), unsafe_allow_html=True)
        with kp3:
            st.markdown(render_metric_card("💰", "Monthly GWP", f"{currency}{total_gwp:,.0f}", "Gross Written"), unsafe_allow_html=True)
        with kp4:
            st.markdown(render_metric_card("⚠️", "High/Critical Exposure", f"{high_crit_pct:.1f}%", "Hazard ≥ 50"), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        c_pt1, c_pt2 = st.columns([2, 1])
        with c_pt1:
            st.caption("Distribution of Synthetic Policyholder Risk Scores:")
            hist_counts, bin_edges = np.histogram(dataset_df["hazard_index"], bins=20)
            hist_df = pd.DataFrame({
                "Risk Index Bin": [f"{bin_edges[i]:.0f}-{bin_edges[i+1]:.0f}" for i in range(len(hist_counts))],
                "Policyholders": hist_counts,
            })
            st.bar_chart(hist_df.set_index("Risk Index Bin"), color="#6366f1", height=280)

        with c_pt2:
            st.caption("Portfolio Risk Band Breakdown:")
            band_series = dataset_df["risk_tier"].value_counts()
            st.dataframe(
                pd.DataFrame({
                    "Risk Tier": band_series.index,
                    "Count": band_series.values,
                    "Portfolio %": (band_series.values / total_policies * 100).round(1)
                }),
                use_container_width=True,
                hide_index=True,
            )

        st.markdown('<div class="section-header">📁 Batch Applicant Risk Scoring Suite</div>', unsafe_allow_html=True)
        
        batch_mode = st.radio(
            "Batch Assessment Mode:",
            ["Standard Benchmark Fleet (10 Applicants)", "Upload Custom CSV Portfolio"],
            horizontal=True,
        )

        if batch_mode == "Standard Benchmark Fleet (10 Applicants)":
            sample_applicants = pd.DataFrame({
                "applicant_id": [f"APP-{1000+i}" for i in range(10)],
                "driver_age": [19, 23, 28, 35, 42, 55, 68, 74, 31, 26],
                "past_accidents": [0, 2, 0, 1, 0, 0, 1, 3, 4, 0],
                "visibility": [weather_data["visibility"]] * 10,
                "wind_speed": [weather_data["wind_speed"]] * 10,
                "temperature": [weather_data["temperature"]] * 10,
                "is_raining": [weather_data["is_raining"]] * 10,
            })

            scores = model.predict_batch(sample_applicants)
            sample_applicants["hazard_score"] = np.round(scores, 1)

            bands = []
            multipliers = []
            final_premiums = []
            decisions = []
            for s in scores:
                b, m, _, _ = get_risk_band(s)
                d = get_underwriting_decision(s)
                bands.append(b)
                multipliers.append(m)
                decisions.append(d["status"])
                final_premiums.append(round(base_premium * m, 2))

            sample_applicants["risk_band"] = bands
            sample_applicants["multiplier"] = multipliers
            sample_applicants["decision"] = decisions
            sample_applicants[f"premium ({currency})"] = final_premiums

            display_batch = sample_applicants[[
                "applicant_id", "driver_age", "past_accidents", "hazard_score", "risk_band", "multiplier", "decision", f"premium ({currency})"
            ]]
            st.dataframe(display_batch, use_container_width=True, hide_index=True)

            csv_buffer = io.StringIO()
            sample_applicants.to_csv(csv_buffer, index=False)
            st.download_button(
                "📥 Download Scored Batch (CSV)",
                data=csv_buffer.getvalue(),
                file_name="batch_scored_policies.csv",
                mime="text/csv",
            )

        else:
            st.markdown("""
            Upload a CSV file containing applicant profiles. Expected columns:
            `driver_age`, `past_accidents` (optional: `visibility`, `wind_speed`, `temperature`, `is_raining`, `applicant_id`).
            Missing weather columns automatically inherit current atmospheric conditions.
            """)
            
            # Template download
            template_df = pd.DataFrame({
                "applicant_id": ["CUST-001", "CUST-002", "CUST-003"],
                "driver_age": [22, 38, 67],
                "past_accidents": [1, 0, 2],
            })
            st.download_button(
                "📄 Download Sample CSV Template",
                data=template_df.to_csv(index=False),
                file_name="applicant_template.csv",
                mime="text/csv",
            )

            uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
            if uploaded_file is not None:
                try:
                    user_df = pd.read_csv(uploaded_file)
                    st.success(f"Loaded {len(user_df)} applicant records.")

                    if "driver_age" not in user_df.columns or "past_accidents" not in user_df.columns:
                        st.error("CSV must contain at least 'driver_age' and 'past_accidents' columns.")
                    else:
                        if "visibility" not in user_df.columns:
                            user_df["visibility"] = float(weather_data["visibility"])
                        if "wind_speed" not in user_df.columns:
                            user_df["wind_speed"] = float(weather_data["wind_speed"])
                        if "temperature" not in user_df.columns:
                            user_df["temperature"] = float(weather_data["temperature"])
                        if "is_raining" not in user_df.columns:
                            user_df["is_raining"] = float(weather_data["is_raining"])

                        batch_scores = model.predict_batch(user_df)
                        user_df["hazard_score"] = np.round(batch_scores, 1)

                        u_bands, u_mults, u_premiums, u_decisions = [], [], [], []
                        for s in batch_scores:
                            b, m, _, _ = get_risk_band(s)
                            d = get_underwriting_decision(s)
                            u_bands.append(b)
                            u_mults.append(m)
                            u_decisions.append(d["status"])
                            u_premiums.append(round(base_premium * m, 2))

                        user_df["risk_band"] = u_bands
                        user_df["multiplier"] = u_mults
                        user_df["underwriting_decision"] = u_decisions
                        user_df[f"premium ({currency})"] = u_premiums

                        st.dataframe(user_df.head(50), use_container_width=True, hide_index=True)

                        out_csv = io.StringIO()
                        user_df.to_csv(out_csv, index=False)
                        st.download_button(
                            "📥 Download All Scored Applicants (CSV)",
                            data=out_csv.getvalue(),
                            file_name="custom_scored_portfolio.csv",
                            mime="text/csv",
                        )
                except Exception as e:
                    st.error(f"Error processing uploaded CSV: {str(e)}")

    # ═══════════════════════════════════════════════════════
    # TAB 3: ML GOVERNANCE & EXPLAINABILITY
    # ═══════════════════════════════════════════════════════
    with tab_ml:
        st.markdown('<div class="section-header">🤖 Model Performance & Evaluation Metrics</div>', unsafe_allow_html=True)
        ev1, ev2, ev3, ev4 = st.columns(4)
        with ev1:
            st.markdown(render_metric_card("🎯", "R² Score", f"{metrics['r2']:.3f}", "Goodness of fit"), unsafe_allow_html=True)
        with ev2:
            st.markdown(render_metric_card("📉", "Mean Absolute Error", f"{metrics['mae']:.2f}", "pts on 0-100 scale"), unsafe_allow_html=True)
        with ev3:
            st.markdown(render_metric_card("🌲", "Random Forest Trees", "200", "max_depth=12"), unsafe_allow_html=True)
        with ev4:
            st.markdown(render_metric_card("📊", "Synthetic Samples", f"{metrics['n_samples']:,}", "80/20 train/test split"), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">⚖️ Global Feature Importance (MDI)</div>', unsafe_allow_html=True)
        fi_df = model.get_feature_importance_df()

        f_col1, f_col2 = st.columns([3, 2])
        with f_col1:
            st.bar_chart(fi_df.set_index("Feature")["Importance"], color="#818cf8", height=280)
        with f_col2:
            st.dataframe(
                fi_df[["Feature", "Percentage"]].sort_values("Percentage", ascending=False),
                use_container_width=True,
                hide_index=True,
            )

        st.markdown('<div class="section-header">🔍 Training Dataset Sample Inspection</div>', unsafe_allow_html=True)
        with st.expander("View First 50 Synthetic Training Records", expanded=False):
            preview = model.dataset.head(50).copy()
            preview["is_raining"] = preview["is_raining"].map({1.0: "Yes", 0.0: "No"})
            st.dataframe(preview, use_container_width=True, hide_index=True)

            dset_csv = io.StringIO()
            model.dataset.to_csv(dset_csv, index=False)
            st.download_button(
                "📥 Export Full Synthetic Dataset (2,500 rows CSV)",
                data=dset_csv.getvalue(),
                file_name="synthetic_underwriting_data.csv",
                mime="text/csv",
            )

    # ═══════════════════════════════════════════════════════
    # TAB 4: ACTUARIAL METHODOLOGY & ARCHITECTURE
    # ═══════════════════════════════════════════════════════
    with tab_docs:
        st.markdown('<div class="section-header">📘 Actuarial Pricing Formulation</div>', unsafe_allow_html=True)
        st.markdown(r"""
        The dynamic risk index $H \in [0, 100]$ is governed by domain-grounded non-linear risk attribution:
        $$H = \min\left(100, \, R_{\text{age}} + R_{\text{accidents}} + R_{\text{visibility}} + R_{\text{wind}} + R_{\text{temp}} + R_{\text{rain}} + \epsilon\right)$$

        Where:
        - **$R_{\text{age}}$**: +25 points for young drivers ($<25$), +15 points for mature drivers ($>65$), 0 otherwise.
        - **$R_{\text{accidents}}$**: $+8 \times N_{\text{accidents}}$ (points from prior loss history).
        - **$R_{\text{visibility}}$**: $\operatorname{clamp}\left(100 - \frac{V_{\text{meters}}}{100}, \, 0, \, 40\right)$.
        - **$R_{\text{wind}}$**: $\operatorname{clamp}\left(\frac{W_{\text{km/h}}}{3}, \, 0, \, 20\right)$.
        - **$R_{\text{temp}}$**: $+10$ points if temperature $<0^\circ\text{C}$ or $>40^\circ\text{C}$.
        - **$R_{\text{rain}}$**: $+12$ points for active precipitation (reduced friction coefficient).
        - **$\epsilon \sim \mathcal{N}(0, 3)$**: Stochastic environmental disturbance.

        ### Premium Schedule:
        The adjusted premium $P_{\text{adj}}$ is determined via the risk tier multiplier $M(H)$:
        $$P_{\text{adj}} = P_{\text{base}} \times M(H)$$
        """)

        # Risk band table
        band_data = []
        for b_name, b_info in RISK_BANDS.items():
            lo, hi = b_info["range"]
            band_data.append({
                "Risk Tier": b_name,
                "Hazard Index Range": f"{lo} – {hi - 1}",
                "Premium Multiplier": f"x{b_info['multiplier']:.2f}",
                "Loading": f"+{int((b_info['multiplier'] - 1) * 100)}%",
                "Actuarial Description": b_info["description"],
            })
        st.table(pd.DataFrame(band_data))

        st.markdown("""
        ### Privacy & Data Governance (GDPR / CCPA)
        - **Zero PII**: The engine never collects, stores, or processes Personally Identifiable Information (no names, SSNs, phone numbers, or exact addresses).
        - **Stateless Inference**: Driver profiles and weather observations are evaluated entirely in volatile memory.
        - **Parametric Transparency**: Every quote provides factor decomposition explaining the premium adjustment to policyholders.
        """)

    # ═══════════════════════════════════════════════════════
    # FOOTER
    # ═══════════════════════════════════════════════════════
    st.markdown("""
    <div style="text-align:center; padding:2.5rem 0 1rem; color:#475569; font-size:0.8rem; border-top:1px solid rgba(255,255,255,0.06); margin-top:2.5rem;">
      🛡️ <strong>InsurTech AI Dynamic Risk Profiler</strong> · Built with RandomForest ML & OpenWeatherMap REST API<br>
      <span style="color:#334155;">Stateless In-Memory Execution · Privacy-Compliant Synthetic Modeling · Actuarial Underwriting Quoter</span>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
