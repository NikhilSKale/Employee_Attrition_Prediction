"""
Optimized Model Training Module
Trains models using only the top 7 most important features
"""

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from preprocessing_optimized import load_raw_data, preprocess_data, prepare_train_test_data, get_selected_features

PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
METRICS_PATH = ARTIFACTS_DIR / "metrics_optimized.json"
NN_SCALER_PATH = ARTIFACTS_DIR / "nn_scaler_optimized.joblib"


def build_logistic_regression() -> LogisticRegression:
    """Build Logistic Regression model with balanced class weights."""
    return LogisticRegression(
        solver="liblinear",
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
        C=1.0,
    )


def build_decision_tree() -> DecisionTreeClassifier:
    """Build Decision Tree classifier."""
    return DecisionTreeClassifier(
        max_depth=8,  # Reduced depth for fewer features
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42,
        class_weight="balanced",
    )


def build_random_forest() -> RandomForestClassifier:
    """Build Random Forest classifier."""
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=10,  # Reduced depth for fewer features
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )


def build_neural_network(input_shape: int) -> MLPClassifier:
    """
    Build Neural Network (MLP) with optimized architecture for 7 features:
    - Input layer: 7 features
    - 2 hidden layers with fewer neurons (optimized for fewer features)
    - Output layer with sigmoid activation
    """
    model = MLPClassifier(
        hidden_layer_sizes=(32, 16),  # Reduced neurons for fewer features
        activation="relu",
        solver="adam",
        learning_rate="adaptive",
        max_iter=300,  # Increased iterations
        random_state=42,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=15,  # More patience
    )
    
    return model


def train_logistic_regression(X_train: np.ndarray, y_train: np.ndarray) -> LogisticRegression:
    """Train Logistic Regression model."""
    print("\n📊 Training Logistic Regression (Optimized)...")
    model = build_logistic_regression()
    model.fit(X_train, y_train)
    print("✓ Logistic Regression trained")
    return model


def train_decision_tree(X_train: np.ndarray, y_train: np.ndarray) -> DecisionTreeClassifier:
    """Train Decision Tree model."""
    print("\n📊 Training Decision Tree (Optimized)...")
    model = build_decision_tree()
    model.fit(X_train, y_train)
    print("✓ Decision Tree trained")
    return model


def train_random_forest(X_train: np.ndarray, y_train: np.ndarray) -> RandomForestClassifier:
    """Train Random Forest model."""
    print("\n📊 Training Random Forest (Optimized)...")
    model = build_random_forest()
    model.fit(X_train, y_train)
    print("✓ Random Forest trained")
    return model


def train_neural_network(X_train: np.ndarray, y_train: np.ndarray) -> MLPClassifier:
    """Train Neural Network (MLP) model."""
    print("\n📊 Training Neural Network (Optimized)...")
    print("Architecture:")
    print("  - Input Layer: 7 features")
    print("  - Hidden Layer 1: 32 neurons (ReLU)")
    print("  - Hidden Layer 2: 16 neurons (ReLU)")
    print("  - Output Layer: 1 neuron (Sigmoid)")
    print("  - Loss Function: Log Loss (Binary Crossentropy equivalent)")
    print("  - Optimizer: Adam with early stopping")
    
    model = build_neural_network(input_shape=X_train.shape[1])
    model.fit(X_train, y_train)
    
    print(f"✓ Neural Network trained in {model.n_iter_} iterations")
    return model


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray, model_name: str) -> dict:
    """
    Evaluate model using multiple metrics:
    - Accuracy
    - Precision
    - Recall
    - F1 Score
    """
    # Get predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(
        model, "predict_proba"
    ) else y_pred
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    metrics = {
        "Accuracy": round(accuracy, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1 Score": round(f1, 4),
    }
    
    print(f"\n{model_name} Metrics:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value}")
    
    return metrics


def save_models(lr_model, dt_model, rf_model, nn_model) -> None:
    """Save all trained models."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    joblib.dump(lr_model, MODELS_DIR / "logistic_regression_optimized.joblib")
    joblib.dump(dt_model, MODELS_DIR / "decision_tree_optimized.joblib")
    joblib.dump(rf_model, MODELS_DIR / "random_forest_optimized.joblib")
    joblib.dump(nn_model, MODELS_DIR / "neural_network_optimized.joblib")
    
    print(f"\n✓ Optimized models saved to {MODELS_DIR}")


def save_metrics(all_metrics: dict) -> None:
    """Save evaluation metrics to JSON."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=4)
    
    print(f"✓ Optimized metrics saved to {METRICS_PATH}")


if __name__ == "__main__":
    print("=" * 70)
    print("OPTIMIZED MODEL TRAINING (Top 7 Features)")
    print("=" * 70)
    
    # Load and prepare data
    df = load_raw_data()
    df = preprocess_data(df)  # Select only top 7 features
    X_train, X_test, y_train, y_test, feature_names = prepare_train_test_data(df)
    
    print(f"Training with {len(get_selected_features())} selected features:")
    for i, feature in enumerate(get_selected_features(), 1):
        print(f"  {i}. {feature}")
    print()
    
    # Train all models
    lr_model = train_logistic_regression(X_train, y_train)
    dt_model = train_decision_tree(X_train, y_train)
    rf_model = train_random_forest(X_train, y_train)
    nn_model = train_neural_network(X_train, y_train)
    
    # Evaluate models
    all_metrics = {}
    all_metrics["Logistic Regression"] = evaluate_model(lr_model, X_test, y_test, "Logistic Regression")
    all_metrics["Decision Tree"] = evaluate_model(dt_model, X_test, y_test, "Decision Tree")
    all_metrics["Random Forest"] = evaluate_model(rf_model, X_test, y_test, "Random Forest")
    all_metrics["Neural Network"] = evaluate_model(nn_model, X_test, y_test, "Neural Network")
    
    # Save models and metrics
    save_models(lr_model, dt_model, rf_model, nn_model)
    save_metrics(all_metrics)
    
    print("\n✓ Optimized model training completed successfully!")
    print("✓ Models now trained on only the most important features!")
