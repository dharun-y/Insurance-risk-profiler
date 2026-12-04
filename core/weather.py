"""
Live OpenWeatherMap Client & Environmental Simulator.
Handles real-time REST API consumption and offline preset simulation.
"""
from typing import Dict, Any, Optional
import requests
from core.config import OWM_API_KEY, OWM_BASE_URL, WEATHER_PRESETS


def fetch_live_weather(city: str, api_key: Optional[str] = None, timeout: int = 8) -> Dict[str, Any]:
    """
    Fetches real-time weather data from OpenWeatherMap REST API.
    Returns structured dictionary with parsed metrics.
    """
    key = api_key if api_key else OWM_API_KEY
    if not key or key.strip() == "":
        return {
            "success": False,
            "error": "OpenWeatherMap API key is missing. Please provide a key or use Simulation Mode.",
        }

    params = {
        "q": city.strip(),
        "appid": key.strip(),
        "units": "metric",
    }

    try:
        resp = requests.get(OWM_BASE_URL, params=params, timeout=timeout)
        if resp.status_code == 401:
            return {
                "success": False,
                "error": "Invalid API key or unauthorized access. You can use Simulation Mode instead.",
            }
        if resp.status_code == 404:
            return {
                "success": False,
                "error": f"City '{city}' not found. Please try specifying 'City,Country' (e.g. 'London,UK' or 'Tokyo,JP').",
            }
        resp.raise_for_status()
        data = resp.json()

        weather_entry = data.get("weather", [{}])[0]
        weather_id = weather_entry.get("id", 800)
        is_raining = 1.0 if (200 <= weather_id <= 622) else 0.0
        condition = weather_entry.get("description", "Clear").title()
        icon_code = weather_entry.get("icon", "01d")

        wind_speed_kmh = data.get("wind", {}).get("speed", 0.0) * 3.6
        visibility_m = data.get("visibility", 10000)

        return {
            "success": True,
            "is_simulation": False,
            "city": data.get("name", city),
            "country": data.get("sys", {}).get("country", ""),
            "visibility": float(visibility_m),
            "wind_speed": float(round(wind_speed_kmh, 1)),
            "temperature": float(round(data.get("main", {}).get("temp", 20.0), 1)),
            "humidity": int(data.get("main", {}).get("humidity", 50)),
            "is_raining": is_raining,
            "condition": condition,
            "icon_code": icon_code,
            "feels_like": float(round(data.get("main", {}).get("feels_like", 20.0), 1)),
            "pressure": int(data.get("main", {}).get("pressure", 1013)),
            "timestamp": data.get("dt", 0),
        }

    except requests.exceptions.ConnectionError:
        return {
            "success": False,
            "error": "Network connection error. Check internet connection or switch to Simulation Mode.",
        }
    except requests.exceptions.Timeout:
        return {
            "success": False,
            "error": "Request timed out while contacting OpenWeatherMap. Switch to Simulation Mode or retry.",
        }
    except Exception as e:
        return {
            "success": False,
            "error": f"Weather API error: {str(e)}",
        }


def get_simulated_weather(preset_name: str, custom_city: str = "Simulation Lab") -> Dict[str, Any]:
    """Returns weather conditions based on predefined extreme/typical weather scenarios."""
    preset = WEATHER_PRESETS.get(preset_name, list(WEATHER_PRESETS.values())[0])

    return {
        "success": True,
        "is_simulation": True,
        "city": custom_city,
        "country": "SIM",
        "visibility": float(preset["visibility"]),
        "wind_speed": float(preset["wind_speed"]),
        "temperature": float(preset["temperature"]),
        "humidity": int(preset["humidity"]),
        "is_raining": float(preset["is_raining"]),
        "condition": preset["condition"],
        "icon_code": preset["icon_code"],
        "feels_like": float(preset["feels_like"]),
        "pressure": 1013,
        "timestamp": 0,
    }

