"""
Optimized Prediction Module
Provides prediction functionality using only the top 7 most important features
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from preprocessing_optimized import get_feature_names, get_selected_features

PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor_optimized.joblib"
METADATA_PATH = ARTIFACTS_DIR / "preprocessing_metadata_optimized.json"


class AttritionPredictorOptimized:
    """Optimized predictor using only the top 7 most important features."""
    
    def __init__(self):
        """Initialize and load optimized models and preprocessor."""
        self.lr_model = joblib.load(MODELS_DIR / "logistic_regression_optimized.joblib")
        self.dt_model = joblib.load(MODELS_DIR / "decision_tree_optimized.joblib")
        self.rf_model = joblib.load(MODELS_DIR / "random_forest_optimized.joblib")
        self.nn_model = joblib.load(MODELS_DIR / "neural_network_optimized.joblib")
        self.scaler = joblib.load(PREPROCESSOR_PATH)
        self.feature_names = get_feature_names()
        self.selected_features = get_selected_features()
        
        # Load training data statistics for UI value transformation
        processed_data = np.load(ARTIFACTS_DIR / "processed_data_optimized.npz")
        X_train = processed_data["X_train"]
        self.feature_mins = X_train.min(axis=0)
        self.feature_maxs = X_train.max(axis=0)
        
        # Load training data statistics for UI value transformation
        processed_data = np.load(ARTIFACTS_DIR / "processed_data_optimized.npz")
        X_train = processed_data["X_train"]
        self.feature_mins = X_train.min(axis=0)
        self.feature_maxs = X_train.max(axis=0)
        
        # Load training data statistics for UI value transformation
        processed_data = np.load(ARTIFACTS_DIR / "processed_data_optimized.npz")
        X_train = processed_data["X_train"]
        self.feature_mins = X_train.min(axis=0)
        self.feature_maxs = X_train.max(axis=0)
    
    def predict_single(self, features: dict) -> dict:
        """
        Predict attrition for a single employee using only selected features.
        
        Args:
            features: Dictionary with only the 7 selected feature values
        
        Returns:
            Dictionary with prediction and risk score
        """
        # Validate that only selected features are provided
        provided_features = set(features.keys())
        required_features = set(self.selected_features)
        
        if provided_features != required_features:
            missing = required_features - provided_features
            extra = provided_features - required_features
            error_msg = "Feature mismatch. "
            if missing:
                error_msg += f"Missing features: {missing}. "
            if extra:
                error_msg += f"Extra features provided: {extra}. "
            error_msg += f"Required features: {self.selected_features}"
            raise ValueError(error_msg)
        
        # Create feature array in correct order
        # Transform UI 0-1 values to model input scale (training data range)
        feature_values = []
        for i, fname in enumerate(self.selected_features):
            ui_value = features[fname]  # 0-1 from UI
            # Map to training data range: 0 -> min, 1 -> max
            model_value = ui_value * (self.feature_maxs[i] - self.feature_mins[i]) + self.feature_mins[i]
            feature_values.append(model_value)
        
        feature_array = np.array(feature_values).reshape(1, -1)
        
        # No additional scaling needed since we're already in the right range
        feature_scaled = feature_array
        
        # Get predictions from all models
        lr_pred = self.lr_model.predict_proba(feature_scaled)[0][1]
        dt_pred = self.dt_model.predict_proba(feature_scaled)[0][1]
        rf_pred = self.rf_model.predict_proba(feature_scaled)[0][1]
        nn_pred = self.nn_model.predict_proba(feature_scaled)[0][1]
        
        # Ensemble prediction (weighted - RF gets highest weight due to best performance)
        weights = {"lr": 0.05, "dt": 0.05, "rf": 0.8, "nn": 0.1}  # Further increased RF weight
        risk_score = (
            lr_pred * weights["lr"] +
            dt_pred * weights["dt"] +
            rf_pred * weights["rf"] +
            nn_pred * weights["nn"]
        )
        prediction = "Yes" if risk_score > 0.5 else "No"
        
        return {
            "attrition_prediction": prediction,
            "risk_score": round(risk_score * 100, 2),
            "lr_score": round(lr_pred * 100, 2),
            "dt_score": round(dt_pred * 100, 2),
            "rf_score": round(rf_pred * 100, 2),
            "nn_score": round(nn_pred * 100, 2),
            "features_used": self.selected_features,
            "feature_count": len(self.selected_features)
        }
    
    def predict_batch(self, features_list: list) -> list:
        """Predict attrition for multiple employees."""
        predictions = []
        for features in features_list:
            predictions.append(self.predict_single(features))
        return predictions
    
    def get_feature_importance(self) -> dict:
        """Get feature importance from Random Forest model."""
        if hasattr(self.rf_model, 'feature_importances_'):
            importance_dict = {}
            for feature, importance in zip(self.feature_names, self.rf_model.feature_importances_):
                importance_dict[feature] = round(importance, 4)
            return importance_dict
        return {}


def predict_attrition_optimized(features: dict) -> dict:
    """
    Main optimized prediction function for use in Streamlit app.
    
    Args:
        features: Dictionary with only the 7 selected features
    
    Returns:
        Dictionary with attrition prediction and risk score
    """
    predictor = AttritionPredictorOptimized()
    return predictor.predict_single(features)


def get_prediction_features() -> list[str]:
    """Get the list of features used for prediction."""
    return get_selected_features()


if __name__ == "__main__":
    print("=" * 70)
    print("OPTIMIZED ATTRITION PREDICTION (Top 7 Features)")
    print("=" * 70)
    
    # Example usage
    predictor = AttritionPredictorOptimized()
    print(f"\n✓ Optimized models loaded with {len(predictor.feature_names)} features")
    print("Selected features:")
    for i, feature in enumerate(predictor.selected_features, 1):
        print(f"  {i}. {feature}")
    
    # Test with sample data (balanced values)
    sample_features = {feature: 0.5 for feature in predictor.selected_features}
    result = predictor.predict_single(sample_features)
    
    print("\nSample Prediction (balanced features):")
    print(f"  Attrition: {result['attrition_prediction']}")
    print(f"  Risk Score: {result['risk_score']}%")
    print("\nModel-wise Scores:")
    print(f"  Logistic Regression: {result['lr_score']}%")
    print(f"  Decision Tree: {result['dt_score']}%")
    print(f"  Random Forest: {result['rf_score']}%")
    print(f"  Neural Network: {result['nn_score']}%")
    
    # Test with high-risk features
    high_risk_features = {
        "Job_Satisfaction": 0.9,      # High satisfaction (more likely to stay)
        "Performance_Rating": 0.1,    # Low performance (more likely to leave)
        "Distance_From_Home": 0.9,    # Far from home (more likely to leave)
        "Years_At_Company": 0.1,      # New employee (more likely to leave)
        "Work_Life_Balance": 0.1,     # Poor work-life balance (more likely to leave)
        "Employee_Role": 0.8,         # Higher role
        "Education_Level": 0.2        # Lower education
    }
    
    result_high_risk = predictor.predict_single(high_risk_features)
    print("\nHigh-Risk Prediction:")
    print(f"  Attrition: {result_high_risk['attrition_prediction']}")
    print(f"  Risk Score: {result_high_risk['risk_score']}%")
    
    # Test with low-risk features
    low_risk_features = {
        "Job_Satisfaction": 0.1,      # Low satisfaction (more likely to leave)
        "Performance_Rating": 0.9,    # High performance (more likely to stay)
        "Distance_From_Home": 0.1,    # Close to home (more likely to stay)
        "Years_At_Company": 0.9,      # Long-tenured (more likely to stay)
        "Work_Life_Balance": 0.9,     # Good work-life balance (more likely to stay)
        "Employee_Role": 0.2,         # Lower role
        "Education_Level": 0.8        # Higher education
    }
    
    result_low_risk = predictor.predict_single(low_risk_features)
    print("\nLow-Risk Prediction:")
    print(f"  Attrition: {result_low_risk['attrition_prediction']}")
    print(f"  Risk Score: {result_low_risk['risk_score']}%")
