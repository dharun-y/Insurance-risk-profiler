"""
Synthetic Dataset Generator for Insurance Underwriting & Hazard Modeling.
Compliant with GDPR/CCPA (Zero PII, fully synthetic).
"""
import numpy as np
import pandas as pd
from core.config import N_SAMPLES, RANDOM_STATE

FEATURES = [
    "driver_age",
    "past_accidents",
    "visibility",
    "wind_speed",
    "temperature",
    "is_raining",
]

def calculate_theoretical_hazard(
    driver_age: np.ndarray,
    past_accidents: np.ndarray,
    visibility: np.ndarray,
    wind_speed: np.ndarray,
    temperature: np.ndarray,
    is_raining: np.ndarray,
) -> tuple:
    """
    Computes domain-grounded risk contributions and composite hazard index (0-100).
    Returns (hazard_index, breakdown_dict).
    """
    age_risk = np.where(driver_age < 25, 25.0, np.where(driver_age > 65, 15.0, 0.0))
    acc_risk = past_accidents * 8.0
    vis_risk = np.clip(100.0 - (visibility / 100.0), 0.0, 40.0)
    wind_risk = np.clip(wind_speed / 3.0, 0.0, 20.0)
    temp_risk = np.where((temperature < 0.0) | (temperature > 40.0), 10.0, 0.0)
    rain_risk = is_raining * 12.0

    raw_hazard = age_risk + acc_risk + vis_risk + wind_risk + temp_risk + rain_risk
    hazard_index = np.clip(raw_hazard, 0.0, 100.0)

    breakdown = {
        "age_risk": age_risk,
        "accident_risk": acc_risk,
        "visibility_risk": vis_risk,
        "wind_risk": wind_risk,
        "temperature_risk": temp_risk,
        "rain_risk": rain_risk,
    }
    return hazard_index, breakdown


def generate_synthetic_dataset(n_samples: int = N_SAMPLES, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """
    Generates realistic driver demographic and environmental observation records.
    Features:
      - driver_age: 18 - 80 yrs
      - past_accidents: 0 - 7 prior claims
      - visibility: 100 - 10,000 meters
      - wind_speed: 0 - 120 km/h
      - temperature: -20 to 50 deg C
      - is_raining: 0 or 1
      - hazard_index: 0 to 100
    """
    rng = np.random.default_rng(random_state)

    driver_age = rng.integers(18, 80, n_samples)
    past_accidents = rng.integers(0, 8, n_samples)
    visibility = rng.uniform(100, 10000, n_samples)
    wind_speed = rng.uniform(0, 120, n_samples)
    temperature = rng.uniform(-20, 50, n_samples)
    is_raining = rng.integers(0, 2, n_samples).astype(float)

    raw_hazard, _ = calculate_theoretical_hazard(
        driver_age, past_accidents, visibility, wind_speed, temperature, is_raining
    )
    noise = rng.normal(0, 3, n_samples)
    hazard_index = np.clip(raw_hazard + noise, 0, 100)

    df = pd.DataFrame({
        "driver_age": driver_age,
        "past_accidents": past_accidents,
        "visibility": np.round(visibility, 1),
        "wind_speed": np.round(wind_speed, 1),
        "temperature": np.round(temperature, 1),
        "is_raining": is_raining,
        "hazard_index": np.round(hazard_index, 2),
    })

    return df

