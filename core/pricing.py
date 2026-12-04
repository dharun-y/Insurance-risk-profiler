"""
Actuarial Dynamic Pricing Engine and Risk Band Analytics.
"""
from typing import Dict, Any, Tuple, List
import uuid
import datetime
import numpy as np
from core.config import RISK_BANDS


def get_risk_band(hazard_score: float) -> Tuple[str, float, str, str]:
    """
    Classifies hazard index (0-100) into risk tier.
    Returns: (band_name, multiplier, hex_color, description)
    """
    clamped_score = float(np.clip(hazard_score, 0.0, 100.0))
    for band_name, info in RISK_BANDS.items():
        low, high = info["range"]
        if low <= clamped_score < high:
            return band_name, info["multiplier"], info["color"], info["description"]
    # Fallback upper boundary
    critical = RISK_BANDS["🔴 Critical Risk"]
    return "🔴 Critical Risk", critical["multiplier"], critical["color"], critical["description"]


def calculate_premium(base_premium: float, multiplier: float) -> float:
    """Calculates risk-adjusted premium rounded to 2 decimal places."""
    return round(float(base_premium) * float(multiplier), 2)


def get_underwriting_decision(hazard_score: float) -> Dict[str, Any]:
    """
    Returns actuarial underwriting decision, binding authority,
    and loss mitigation recommendations based on hazard index.
    """
    clamped = float(np.clip(hazard_score, 0.0, 100.0))
    if clamped < 25.0:
        return {
            "status": "APPROVED",
            "decision_code": "UW-AUTO-BIND",
            "badge": "✅ AUTO-BIND ELIGIBLE",
            "action": "Immediate policy issuance. Safe driving profile with minimal environmental hazard.",
            "authority": "Tier 1 Instant Underwriting",
            "recommendations": [
                "Maintain clean driving record to qualify for preferred driver renewal discount.",
                "Eligible for telematics opt-in dividend after 12 consecutive claims-free months.",
            ],
        }
    elif clamped < 50.0:
        return {
            "status": "APPROVED_WITH_LOADING",
            "decision_code": "UW-CONDITIONAL",
            "badge": "🟡 CONDITIONAL APPROVAL",
            "action": "Approved with standard actuarial risk surcharge applied (+35%).",
            "authority": "Tier 2 Automated Underwriter",
            "recommendations": [
                "Complete an accredited defensive driving course for a 10% rate offset.",
                "Enable proactive severe weather alert notifications on mobile policy app.",
            ],
        }
    elif clamped < 75.0:
        return {
            "status": "MANUAL_REVIEW_REQUIRED",
            "decision_code": "UW-ESCALATION",
            "badge": "🟠 UNDERWRITING REVIEW REQUIRED",
            "action": "Elevated hazard profile. Underwriting sign-off or telematics verification recommended.",
            "authority": "Senior Risk Actuary",
            "recommendations": [
                "Mandatory telematics device installation to monitor speed and braking telemetry.",
                "Recommend winter or all-weather certified tire inspection for cold weather regions.",
                "Option to increase comprehensive deductible by 20% to mitigate monthly surcharge.",
            ],
        }
    else:
        return {
            "status": "CRITICAL_HAZARD_SURCHARGE",
            "decision_code": "UW-RESTRICTED",
            "badge": "🔴 RESTRICTED COVERAGE / HIGH RISK",
            "action": "Severe risk threshold exceeded (+140% loading). Subject to specialized perils exclusion.",
            "authority": "Chief Underwriting Officer (CUO)",
            "recommendations": [
                "Apply mandatory 2.40x high-hazard risk multiplier with parametric deductible rider.",
                "Require proof of covered garage parking during extreme weather storm alerts.",
                "Implement 30-day telematics probationary evaluation period before standard renewal.",
            ],
        }


def decompose_risk_factors(
    driver_age: int,
    past_accidents: int,
    visibility: float,
    wind_speed: float,
    temperature: float,
    is_raining: float,
) -> Dict[str, Any]:
    """
    Decomposes hazard drivers into individual point contributions
    to provide actuarial explainability for underwriting quotes.
    """
    age_pts = 25.0 if driver_age < 25 else (15.0 if driver_age > 65 else 0.0)
    acc_pts = float(past_accidents * 8.0)
    vis_pts = float(np.clip(100.0 - (visibility / 100.0), 0.0, 40.0))
    wind_pts = float(np.clip(wind_speed / 3.0, 0.0, 20.0))
    temp_pts = 10.0 if (temperature < 0.0 or temperature > 40.0) else 0.0
    rain_pts = 12.0 if is_raining > 0.5 else 0.0

    total = age_pts + acc_pts + vis_pts + wind_pts + temp_pts + rain_pts
    factor_list = [
        {"factor": "Driver Age Profile", "points": age_pts, "category": "Demographic", "pct": round(age_pts / max(total, 1) * 100, 1)},
        {"factor": "Accident History (3yr)", "points": acc_pts, "category": "Behavioral", "pct": round(acc_pts / max(total, 1) * 100, 1)},
        {"factor": "Reduced Visibility", "points": round(vis_pts, 1), "category": "Environmental", "pct": round(vis_pts / max(total, 1) * 100, 1)},
        {"factor": "Crosswind Hazard", "points": round(wind_pts, 1), "category": "Environmental", "pct": round(wind_pts / max(total, 1) * 100, 1)},
        {"factor": "Extreme Temperature", "points": temp_pts, "category": "Environmental", "pct": round(temp_pts / max(total, 1) * 100, 1)},
        {"factor": "Active Precipitation", "points": rain_pts, "category": "Environmental", "pct": round(rain_pts / max(total, 1) * 100, 1)},
    ]

    return {
        "total_theoretical_points": round(total, 1),
        "factors": sorted(factor_list, key=lambda x: x["points"], reverse=True),
        "driver_behavior_pts": round(age_pts + acc_pts, 1),
        "environmental_pts": round(vis_pts + wind_pts + temp_pts + rain_pts, 1),
    }


def generate_policy_quote(
    base_premium: float,
    hazard_score: float,
    driver_age: int,
    past_accidents: int,
    weather_dict: Dict[str, Any],
    currency_symbol: str = "₹",
) -> Dict[str, Any]:
    """Generates an official underwriting quote report with unique identifier and breakdown."""
    band_name, multiplier, color, desc = get_risk_band(hazard_score)
    final_premium = calculate_premium(base_premium, multiplier)
    variance = round(final_premium - base_premium, 2)
    decision = get_underwriting_decision(hazard_score)
    breakdown = decompose_risk_factors(
        driver_age,
        past_accidents,
        weather_dict.get("visibility", 10000),
        weather_dict.get("wind_speed", 0.0),
        weather_dict.get("temperature", 20.0),
        weather_dict.get("is_raining", 0.0),
    )

    quote_id = f"POL-{datetime.datetime.now().strftime('%Y%m%d')}-{str(uuid.uuid4())[:8].upper()}"

    formatted_slip = (
        f"=======================================================================\n"
        f"               INSURTECH UNDERWRITING POLICY SLIP                      \n"
        f"=======================================================================\n"
        f"Policy ID:           {quote_id}\n"
        f"Generated:           {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
        f"Risk Tier:           {band_name} (Hazard Score: {hazard_score:.1f}/100)\n"
        f"Underwriting Action: {decision['badge']}\n"
        f"Pricing Schedule:    {currency_symbol}{base_premium:,.2f} base * x{multiplier:.2f} = {currency_symbol}{final_premium:,.2f}/mo\n"
        f"Net Risk Delta:      {'+' if variance >= 0 else ''}{currency_symbol}{variance:,.2f}/month\n"
        f"-----------------------------------------------------------------------\n"
        f"Driver Profile:      Age {driver_age} yrs | Past Incidents: {past_accidents}\n"
        f"Atmosphere:          {weather_dict.get('city', 'Unknown')} ({weather_dict.get('condition', 'Clear')}, {weather_dict.get('temperature', 20)}°C)\n"
        f"======================================================================="
    )

    return {
        "quote_id": quote_id,
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC"),
        "currency": currency_symbol,
        "base_premium": base_premium,
        "adjusted_premium": final_premium,
        "premium_delta": variance,
        "hazard_score": round(hazard_score, 1),
        "risk_band": band_name,
        "risk_multiplier": multiplier,
        "band_color": color,
        "band_description": desc,
        "underwriting_decision": decision,
        "formatted_slip": formatted_slip,
        "driver_profile": {
            "driver_age": driver_age,
            "past_accidents": past_accidents,
        },
        "environmental_profile": {
            "location": f"{weather_dict.get('city', 'Unknown')}, {weather_dict.get('country', '')}",
            "condition": weather_dict.get("condition", "Clear"),
            "temperature_c": weather_dict.get("temperature", 20.0),
            "wind_speed_kmh": weather_dict.get("wind_speed", 0.0),
            "visibility_m": weather_dict.get("visibility", 10000),
            "is_raining": bool(weather_dict.get("is_raining", 0.0)),
            "is_simulation": weather_dict.get("is_simulation", False),
        },
        "factor_breakdown": breakdown,
    }
