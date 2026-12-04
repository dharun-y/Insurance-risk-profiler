"""
Insurance Risk Profiler Core Package
"""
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

__all__ = [
    "RISK_BANDS",
    "WEATHER_PRESETS",
    "OWM_API_KEY",
    "InsuranceRiskModel",
    "fetch_live_weather",
    "get_simulated_weather",
    "get_risk_band",
    "calculate_premium",
    "get_underwriting_decision",
    "generate_policy_quote",
    "decompose_risk_factors",
]
