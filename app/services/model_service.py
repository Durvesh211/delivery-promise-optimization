from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from pydantic import BaseModel, ConfigDict, Field


# Resolve project root independently of the working directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"


class DeliveryModelService:

    def __init__(self):
        self.mae_model = CatBoostRegressor()
        self.p90_model = CatBoostRegressor()

        # Load trained models
        self.mae_model.load_model(str(MODEL_DIR / "delivery_mae_model.cbm"))

        self.p90_model.load_model(str(MODEL_DIR / "delivery_p90_model.cbm"))

        # Load metadata
        metadata = joblib.load(MODEL_DIR / "delivery_model_metadata.joblib")

        self.feature_columns = metadata["feature_columns"]
        self.categorical_features = metadata["categorical_features"]
        self.calibration_offset = float(metadata["calibration_offset"])

        # Verify loaded models
        if not self.mae_model.is_fitted():
            raise RuntimeError("MAE model is not fitted.")

        if not self.p90_model.is_fitted():
            raise RuntimeError("P90 model is not fitted.")

        if len(self.feature_columns) != 18:
            raise ValueError("Expected exactly 18 model features.")

        for model in [self.mae_model, self.p90_model]:
            model_features = list(model.feature_names_)
            if model_features and model_features != self.feature_columns:
                raise ValueError("Model feature order does not match metadata.")

    def predict(self, features: dict) -> dict:

        # Validate feature names
        if set(features.keys()) != set(self.feature_columns):
            raise ValueError("Input features do not match model features.")

        # Create input dataframe in training feature order
        input_data = pd.DataFrame([features], columns=self.feature_columns )

        # Prepare categorical and numerical features
        for column in self.feature_columns:
            if column in self.categorical_features:
                input_data[column] = input_data[column].astype(str)
            else:
                input_data[column] = pd.to_numeric(
                    input_data[column],
                    errors="raise")

        # Generate predictions
        mae_days = float(self.mae_model.predict(input_data)[0])

        raw_p90_days = float(self.p90_model.predict(input_data)[0])

        calibrated_p90_days = (raw_p90_days + self.calibration_offset)

        promised_days = int(np.ceil(calibrated_p90_days))

        return {
            "mae_estimate_days": mae_days,
            "raw_p90_days": raw_p90_days,
            "calibrated_p90_days": calibrated_p90_days,
            "promised_delivery_days": promised_days
        }


    def predict_batch(self, records: list[dict]) -> list[dict]:

        if not records:
            raise ValueError("At least one order is required.")

        # Verify feature names for every order
        expected_features = set(self.feature_columns)

        for record in records:
            if set(record.keys()) != expected_features:
                raise ValueError("Input features do not match model features.")

        # Create one DataFrame containing all orders
        input_data = pd.DataFrame(
            records,
            columns=self.feature_columns
        )

        # Convert categorical and numerical columns
        for column in self.feature_columns:
            if column in self.categorical_features:
                input_data[column] = input_data[column].astype(str)
            else:
                input_data[column] = pd.to_numeric(
                    input_data[column],
                    errors="raise"
                )

        # Predict all orders together
        mae_predictions = self.mae_model.predict(input_data)
        p90_predictions = self.p90_model.predict(input_data)

        results = []

        for mae, p90 in zip(mae_predictions, p90_predictions):

            calibrated_p90 = float(p90 + self.calibration_offset)

            results.append({
                "mae_estimate_days": float(mae),
                "raw_p90_days": float(p90),
                "calibrated_p90_days": calibrated_p90,
                "promised_delivery_days": int(np.ceil(calibrated_p90))
            })

        return results