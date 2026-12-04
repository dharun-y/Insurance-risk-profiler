"""
Configuration & Constants for Insurance Risk Profiler
"""
import os

# OpenWeatherMap Configuration
def _load_owm_api_key() -> str:
    """Loads OWM API key from environment, local .env file, or Streamlit secrets."""
    env_key = os.environ.get("OWM_API_KEY", "").strip()
    if env_key:
        return env_key

    env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
    if os.path.isfile(env_path):
        try:
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    if k.strip() == "OWM_API_KEY":
                        val = v.strip().strip('"').strip("'")
                        if val:
                            return val
        except OSError:
            pass

    try:
        import streamlit as st
        return str(st.secrets.get("OWM_API_KEY", "")).strip()
    except Exception:
        return ""

OWM_API_KEY = _load_owm_api_key()
OWM_BASE_URL = "https://api.openweathermap.org/data/2.5/weather"

# ML & Synthetic Data Generation Constants
N_SAMPLES = 2500
RANDOM_STATE = 42

# Risk Band Configuration: Multipliers, Ranges, and Colors
RISK_BANDS = {
    "🟢 Low Risk": {
        "range": (0, 25),
        "multiplier": 1.00,
        "color": "#00C851",
        "description": "Standard baseline risk. Safe driving profile with clear weather.",
    },
    "🟡 Moderate Risk": {
        "range": (25, 50),
        "multiplier": 1.35,
        "color": "#ffbb33",
        "description": "Mild elevation in hazard due to minor weather conditions or youthful driver profile.",
    },
    "🟠 High Risk": {
        "range": (50, 75),
        "multiplier": 1.75,
        "color": "#FF8800",
        "description": "Significant hazard factors present: adverse weather, poor visibility, or prior accidents.",
    },
    "🔴 Critical Risk": {
        "range": (75, 101),
        "multiplier": 2.40,
        "color": "#ff4444",
        "description": "Severe risk threshold exceeded. Multiple compounding risk conditions.",
    },
}

# Weather Preset Scenarios for Simulation & Offline Mode
WEATHER_PRESETS = {
    "☀️ Clear & Sunny": {
        "condition": "Clear Sky",
        "temperature": 24.0,
        "wind_speed": 12.0,
        "visibility": 10000,
        "humidity": 45,
        "is_raining": 0.0,
        "feels_like": 24.5,
        "icon_code": "01d",
    },
    "🌧️ Heavy Rainstorm": {
        "condition": "Heavy Rain & Slippery Asphalt",
        "temperature": 16.0,
        "wind_speed": 45.0,
        "visibility": 3200,
        "humidity": 92,
        "is_raining": 1.0,
        "feels_like": 14.8,
        "icon_code": "10d",
    },
    "🌫️ Dense Fog": {
        "condition": "Thick Fog & Critical Low Visibility",
        "temperature": 8.0,
        "wind_speed": 5.0,
        "visibility": 400,
        "humidity": 98,
        "is_raining": 0.0,
        "feels_like": 7.2,
        "icon_code": "50d",
    },
    "❄️ Sub-Zero Blizzard": {
        "condition": "Freezing Gale & Snow Drift",
        "temperature": -8.0,
        "wind_speed": 75.0,
        "visibility": 1200,
        "humidity": 85,
        "is_raining": 1.0,
        "feels_like": -16.0,
        "icon_code": "13d",
    },
    "🌪️ Severe Gale": {
        "condition": "Extreme Crosswinds & High Hazard",
        "temperature": 20.0,
        "wind_speed": 95.0,
        "visibility": 6000,
        "humidity": 65,
        "is_raining": 0.0,
        "feels_like": 18.0,
        "icon_code": "50d",
    },
    "🔥 Extreme Heatwave": {
        "condition": "Extreme Heat & Tire Blowout Hazard",
        "temperature": 44.0,
        "wind_speed": 18.0,
        "visibility": 9000,
        "humidity": 20,
        "is_raining": 0.0,
        "feels_like": 48.0,
        "icon_code": "01d",
    },
    "🌀 Tropical Cyclone": {
        "condition": "Torrential Downpour & Catastrophic Gale",
        "temperature": 26.0,
        "wind_speed": 120.0,
        "visibility": 800,
        "humidity": 99,
        "is_raining": 1.0,
        "feels_like": 25.0,
        "icon_code": "11d",
    },
}
