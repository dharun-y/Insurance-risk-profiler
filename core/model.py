"""
RandomForest Machine Learning Engine for Insurance Hazard Prediction.
"""
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

from core.config import RANDOM_STATE
from core.synthetic_data import FEATURES, generate_synthetic_dataset


class InsuranceRiskModel:
    """Encapsulates the ML pipeline, scaler, and inference operations."""

    def __init__(self, random_state: int = RANDOM_STATE):
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.model = RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_split=4,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.metrics: Dict[str, float] = {}
        self.feature_names = FEATURES
        self.feature_importances: np.ndarray = np.array([])
        self.dataset: pd.DataFrame = pd.DataFrame()
        self.is_trained: bool = False

    def train(self, df: pd.DataFrame = None) -> Dict[str, Any]:
        """Trains the Random Forest model on the provided or newly generated dataset."""
        if df is None:
            df = generate_synthetic_dataset(random_state=self.random_state)
        self.dataset = df

        X = df[self.feature_names].values
        y = df["hazard_index"].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state
        )

        X_train_sc = self.scaler.fit_transform(X_train)
        X_test_sc = self.scaler.transform(X_test)

        self.model.fit(X_train_sc, y_train)
        y_pred = self.model.predict(X_test_sc)

        self.metrics = {
            "mae": float(mean_absolute_error(y_test, y_pred)),
            "r2": float(r2_score(y_test, y_pred)),
            "rmse": float(root_mean_squared_error(y_test, y_pred)),
            "n_samples": len(df),
            "test_size": len(y_test),
        }
        self.feature_importances = self.model.feature_importances_
        self.is_trained = True

        return self.metrics

    def predict(
        self,
        driver_age: float,
        past_accidents: int,
        visibility: float,
        wind_speed: float,
        temperature: float,
        is_raining: float,
    ) -> float:
        """Runs single-sample inference and returns clipped hazard index [0, 100]."""
        if not self.is_trained:
            self.train()

        features = np.array([[driver_age, past_accidents, visibility, wind_speed, temperature, is_raining]])
        features_sc = self.scaler.transform(features)
        score = self.model.predict(features_sc)[0]
        return float(np.clip(score, 0.0, 100.0))

    def predict_batch(self, df: pd.DataFrame) -> np.ndarray:
        """Batch inference on DataFrame matching feature columns."""
        if not self.is_trained:
            self.train()

        X = df[self.feature_names].values
        X_sc = self.scaler.transform(X)
        preds = self.model.predict(X_sc)
        return np.clip(preds, 0.0, 100.0)

    def get_feature_importance_df(self) -> pd.DataFrame:
        """Returns sorted DataFrame of feature importances."""
        if not self.is_trained:
            self.train()

        display_names = {
            "driver_age": "Driver Age",
            "past_accidents": "Past Accidents",
            "visibility": "Visibility (m)",
            "wind_speed": "Wind Speed (km/h)",
            "temperature": "Temperature (°C)",
            "is_raining": "Precipitation Flag",
        }
        labels = [display_names.get(f, f) for f in self.feature_names]

        df_fi = pd.DataFrame({
            "Feature": labels,
            "RawFeature": self.feature_names,
            "Importance": self.feature_importances,
            "Percentage": (self.feature_importances * 100).round(1),
        }).sort_values("Importance", ascending=True)

        return df_fi

