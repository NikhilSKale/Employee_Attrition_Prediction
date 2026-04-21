"""
Optimized Model Evaluation Script
Evaluates the optimized models trained on top 7 features
"""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
REPORTS_DIR = PROJECT_DIR / "reports"
MODELS_DIR = PROJECT_DIR / "models"

# Create directories if they don't exist
ARTIFACTS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)


def load_processed_data():
    """Load processed data from artifacts."""
    processed_data_path = ARTIFACTS_DIR / "processed_data_optimized.npz"
    if not processed_data_path.exists():
        raise FileNotFoundError(f"Processed data not found at {processed_data_path}")
    
    data = np.load(processed_data_path)
    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]
    
    return X_train, X_test, y_train, y_test


def load_models():
    """Load trained models."""
    from joblib import load
    
    models = {}
    model_files = {
        "Logistic Regression": "logistic_regression_optimized.joblib",
        "Decision Tree": "decision_tree_optimized.joblib",
        "Random Forest": "random_forest_optimized.joblib",
        "Neural Network": "neural_network_optimized.joblib"
    }
    
    for model_name, filename in model_files.items():
        model_path = MODELS_DIR / filename
        if model_path.exists():
            models[model_name] = joblib.load(model_path)
        else:
            print(f"Warning: Model {model_name} not found at {model_path}")
    
    return models


def evaluate_models(X_test, y_test, models):
    """Evaluate all models and return metrics."""
    metrics = {}
    
    for model_name, model in models.items():
        print(f"Evaluating {model_name}...")
        
        # Make predictions
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)
        
        metrics[model_name] = {
            "Accuracy": round(accuracy, 4),
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1 Score": round(f1, 4),
            "AUC": round(auc, 4),
        }
        
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1 Score: {f1:.4f}")
        print(f"  AUC: {auc:.4f}")
        print()
    
    return metrics


def plot_roc_curves(X_test, y_test, models):
    """Plot ROC curves for all models."""
    plt.figure(figsize=(10, 8))
    
    colors = ["blue", "red", "green", "orange"]
    model_names = list(models.keys())
    
    for i, (model_name, model) in enumerate(models.items()):
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        auc = roc_auc_score(y_test, y_pred_proba)
        
        plt.plot(fpr, tpr, color=colors[i], linewidth=2, 
                label=f"{model_name} (AUC = {auc:.3f})")
    
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curves - Optimized Models (Top 7 Features)", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    
    # Save plot
    roc_path = REPORTS_DIR / "roc_curves_optimized.png"
    plt.savefig(roc_path, dpi=300, bbox_inches="tight")
    plt.close()
    
    print(f"ROC curves saved to {roc_path}")


def plot_confusion_matrices(X_test, y_test, models):
    """Plot confusion matrices for all models."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()
    
    model_names = list(models.keys())
    
    for i, (model_name, model) in enumerate(models.items()):
        y_pred = model.predict(X_test)
        
        cm = confusion_matrix(y_test, y_pred)
        
        # Plot confusion matrix
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[i],
                   xticklabels=["No Attrition", "Attrition"],
                   yticklabels=["No Attrition", "Attrition"])
        
        axes[i].set_title(f"{model_name}", fontsize=12, fontweight="bold")
        axes[i].set_ylabel("True Label", fontsize=10)
        axes[i].set_xlabel("Predicted Label", fontsize=10)
    
    plt.suptitle("Confusion Matrices - Optimized Models", fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    # Save plot
    cm_path = REPORTS_DIR / "confusion_matrices_optimized.png"
    plt.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close()
    
    print(f"Confusion matrices saved to {cm_path}")


def save_metrics(metrics):
    """Save metrics to JSON file."""
    metrics_path = ARTIFACTS_DIR / "metrics_optimized.json"
    
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    
    print(f"Metrics saved to {metrics_path}")


def create_model_comparison_report(metrics):
    """Create a detailed model comparison report."""
    report_path = REPORTS_DIR / "model_comparison_optimized.csv"
    
    df = pd.DataFrame(metrics).T
    df.to_csv(report_path)
    
    print(f"Model comparison report saved to {report_path}")
    
    # Print summary
    print("\n" + "="*60)
    print("MODEL COMPARISON SUMMARY (OPTIMIZED)")
    print("="*60)
    print(df.round(4))
    print("\nBest performing models:")
    print(f"Accuracy: {df['Accuracy'].idxmax()} ({df['Accuracy'].max():.4f})")
    print(f"F1 Score: {df['F1 Score'].idxmax()} ({df['F1 Score'].max():.4f})")
    print(f"AUC: {df['AUC'].idxmax()} ({df['AUC'].max():.4f})")


def main():
    """Main evaluation function."""
    print("🔍 Starting Optimized Model Evaluation...")
    print("="*50)
    
    try:
        # Load data and models
        print("Loading processed data...")
        X_train, X_test, y_train, y_test = load_processed_data()
        print(f"Data loaded: {X_train.shape[0]} train, {X_test.shape[0]} test samples")
        print(f"Features: {X_train.shape[1]} (optimized to top 7)")
        
        print("\nLoading models...")
        models = load_models()
        print(f"Loaded {len(models)} models: {list(models.keys())}")
        
        if not models:
            raise ValueError("No models found. Please run train_models_optimized.py first.")
        
        # Evaluate models
        print("\nEvaluating models...")
        metrics = evaluate_models(X_test, y_test, models)
        
        # Save metrics
        save_metrics(metrics)
        
        # Create visualizations
        print("\nGenerating visualizations...")
        plot_roc_curves(X_test, y_test, models)
        plot_confusion_matrices(X_test, y_test, models)
        
        # Create comparison report
        create_model_comparison_report(metrics)
        
        print("\n✅ Evaluation completed successfully!")
        print("📊 Check the reports/ directory for visualizations")
        print("📈 Check the artifacts/ directory for metrics")
        
    except Exception as e:
        print(f"❌ Error during evaluation: {str(e)}")
        raise


if __name__ == "__main__":
    main()
