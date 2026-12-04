"""
Unit and Integration Tests for Insurance Risk Profiler Engine.
"""
import unittest
import numpy as np
import pandas as pd

from core.synthetic_data import generate_synthetic_dataset, calculate_theoretical_hazard
from core.model import InsuranceRiskModel
from core.pricing import (
    get_risk_band,
    calculate_premium,
    get_underwriting_decision,
    decompose_risk_factors,
    generate_policy_quote,
)
from core.weather import get_simulated_weather, fetch_live_weather
from core.config import RISK_BANDS, WEATHER_PRESETS


class TestSyntheticData(unittest.TestCase):
    def test_dataset_generation(self):
        df = generate_synthetic_dataset(n_samples=500, random_state=42)
        self.assertEqual(len(df), 500)
        expected_cols = ["driver_age", "past_accidents", "visibility", "wind_speed", "temperature", "is_raining", "hazard_index"]
        for col in expected_cols:
            self.assertIn(col, df.columns)
        self.assertTrue((df["hazard_index"] >= 0).all())
        self.assertTrue((df["hazard_index"] <= 100).all())

    def test_theoretical_hazard_logic(self):
        # Extreme bad conditions: young age (<25), 5 accidents, low visibility, high wind, freezing, rain
        hazard, breakdown = calculate_theoretical_hazard(
            driver_age=np.array([21]),
            past_accidents=np.array([5]),
            visibility=np.array([200.0]),
            wind_speed=np.array([90.0]),
            temperature=np.array([-5.0]),
            is_raining=np.array([1.0]),
        )
        # 25 (age) + 40 (acc) + ~38 (vis) + 20 (wind) + 10 (temp) + 12 (rain) = 145 -> clipped to 100
        self.assertEqual(hazard[0], 100.0)

        # Perfect safe conditions: 40 yr old, 0 accidents, 10km vis, 10km/h wind, 22C, no rain
        safe_hazard, _ = calculate_theoretical_hazard(
            driver_age=np.array([40]),
            past_accidents=np.array([0]),
            visibility=np.array([10000.0]),
            wind_speed=np.array([10.0]),
            temperature=np.array([22.0]),
            is_raining=np.array([0.0]),
        )
        self.assertLess(safe_hazard[0], 15.0)


class TestModelTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model_wrapper = InsuranceRiskModel(random_state=42)
        cls.metrics = cls.model_wrapper.train(generate_synthetic_dataset(n_samples=1000, random_state=42))

    def test_metrics_thresholds(self):
        self.assertGreater(self.metrics["r2"], 0.85, "Model R2 score should be high on synthetic data")
        self.assertLess(self.metrics["mae"], 6.0, "Model MAE should be low (under 6% of risk scale)")

    def test_single_prediction_bounds(self):
        pred = self.model_wrapper.predict(
            driver_age=30,
            past_accidents=1,
            visibility=8000,
            wind_speed=15,
            temperature=20,
            is_raining=0.0,
        )
        self.assertIsInstance(pred, float)
        self.assertGreaterEqual(pred, 0.0)
        self.assertLessEqual(pred, 100.0)

    def test_batch_prediction(self):
        test_df = pd.DataFrame({
            "driver_age": [20, 35, 70],
            "past_accidents": [0, 2, 4],
            "visibility": [10000, 5000, 500],
            "wind_speed": [10, 40, 90],
            "temperature": [22, 10, -5],
            "is_raining": [0.0, 1.0, 1.0],
        })
        scores = self.model_wrapper.predict_batch(test_df)
        self.assertEqual(len(scores), 3)
        self.assertTrue((scores >= 0.0).all())
        self.assertTrue((scores <= 100.0).all())
        # The third profile has compounding risks and should score higher than the first
        self.assertGreater(scores[2], scores[0])

    def test_feature_importance_format(self):
        fi_df = self.model_wrapper.get_feature_importance_df()
        self.assertEqual(len(fi_df), 6)
        self.assertAlmostEqual(fi_df["Importance"].sum(), 1.0, places=2)


class TestPricingEngine(unittest.TestCase):
    def test_risk_bands(self):
        band, mult, color, _ = get_risk_band(15.0)
        self.assertEqual(band, "🟢 Low Risk")
        self.assertEqual(mult, 1.00)

        band, mult, color, _ = get_risk_band(35.0)
        self.assertEqual(band, "🟡 Moderate Risk")
        self.assertEqual(mult, 1.35)

        band, mult, color, _ = get_risk_band(65.0)
        self.assertEqual(band, "🟠 High Risk")
        self.assertEqual(mult, 1.75)

        band, mult, color, _ = get_risk_band(90.0)
        self.assertEqual(band, "🔴 Critical Risk")
        self.assertEqual(mult, 2.40)

    def test_boundary_clamping(self):
        # Negative scores clamped to Low Risk
        band, mult, _, _ = get_risk_band(-10.0)
        self.assertEqual(band, "🟢 Low Risk")
        # >100 scores clamped to Critical Risk
        band, mult, _, _ = get_risk_band(150.0)
        self.assertEqual(band, "🔴 Critical Risk")

    def test_premium_multiplier(self):
        self.assertEqual(calculate_premium(5000, 1.00), 5000.0)
        self.assertEqual(calculate_premium(5000, 1.35), 6750.0)
        self.assertEqual(calculate_premium(5000, 2.40), 12000.0)

    def test_underwriting_decisions(self):
        d_low = get_underwriting_decision(15.0)
        self.assertEqual(d_low["status"], "APPROVED")
        self.assertEqual(d_low["decision_code"], "UW-AUTO-BIND")
        self.assertGreater(len(d_low["recommendations"]), 0)

        d_mod = get_underwriting_decision(35.0)
        self.assertEqual(d_mod["status"], "APPROVED_WITH_LOADING")

        d_high = get_underwriting_decision(60.0)
        self.assertEqual(d_high["status"], "MANUAL_REVIEW_REQUIRED")

        d_crit = get_underwriting_decision(85.0)
        self.assertEqual(d_crit["status"], "CRITICAL_HAZARD_SURCHARGE")

    def test_risk_factor_decomposition(self):
        decomp = decompose_risk_factors(
            driver_age=20,
            past_accidents=2,
            visibility=5000,
            wind_speed=30,
            temperature=25,
            is_raining=1.0,
        )
        self.assertEqual(decomp["driver_behavior_pts"], 25.0 + 16.0)
        self.assertEqual(len(decomp["factors"]), 6)

    def test_policy_quote_generation(self):
        weather_info = {
            "city": "London",
            "country": "UK",
            "visibility": 8000.0,
            "wind_speed": 20.0,
            "temperature": 15.0,
            "is_raining": 0.0,
            "condition": "Cloudy",
        }
        quote = generate_policy_quote(
            base_premium=5000.0,
            hazard_score=30.0,
            driver_age=32,
            past_accidents=1,
            weather_dict=weather_info,
            currency_symbol="₹",
        )
        self.assertTrue(quote["quote_id"].startswith("POL-"))
        self.assertEqual(quote["currency"], "₹")
        self.assertEqual(quote["base_premium"], 5000.0)
        self.assertIn("underwriting_decision", quote)
        self.assertIn("formatted_slip", quote)
        self.assertIn("factor_breakdown", quote)


class TestWeatherService(unittest.TestCase):
    def test_simulated_weather(self):
        sim = get_simulated_weather("☀️ Clear & Sunny")
        self.assertTrue(sim["success"])
        self.assertTrue(sim["is_simulation"])
        self.assertEqual(sim["visibility"], 10000.0)
        self.assertEqual(sim["is_raining"], 0.0)

    def test_simulated_blizzard(self):
        sim = get_simulated_weather("❄️ Sub-Zero Blizzard")
        self.assertTrue(sim["success"])
        self.assertEqual(sim["temperature"], -8.0)
        self.assertEqual(sim["is_raining"], 1.0)

    def test_simulated_heatwave(self):
        sim = get_simulated_weather("🔥 Extreme Heatwave")
        self.assertTrue(sim["success"])
        self.assertEqual(sim["temperature"], 44.0)

    def test_simulated_cyclone(self):
        sim = get_simulated_weather("🌀 Tropical Cyclone")
        self.assertTrue(sim["success"])
        self.assertEqual(sim["wind_speed"], 120.0)
        self.assertEqual(sim["is_raining"], 1.0)


if __name__ == "__main__":
    unittest.main()
