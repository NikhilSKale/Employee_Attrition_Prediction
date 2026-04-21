"""
Optimized Data Preprocessing Module for Employee Turnover Prediction
Uses only the top 7 most important features for better prediction accuracy
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "employee_turnover.csv"
PREPROCESSOR_PATH = PROJECT_DIR / "artifacts" / "preprocessor_optimized.joblib"
PROCESSED_DATA_PATH = PROJECT_DIR / "artifacts" / "processed_data_optimized.npz"
METADATA_PATH = PROJECT_DIR / "artifacts" / "preprocessing_metadata_optimized.json"

# Top 7 most important features based on Random Forest feature importance
SELECTED_FEATURES = [
    "Job_Satisfaction",        # 15.76% importance, +0.357 correlation
    "Performance_Rating",      # 15.48% importance, +0.340 correlation  
    "Distance_From_Home",      # 14.18% importance, +0.351 correlation
    "Years_At_Company",        # 12.82% importance, +0.296 correlation
    "Work_Life_Balance",       # 12.77% importance, +0.298 correlation
    "Employee_Role",           # 3.42% importance, +0.064 correlation
    "Education_Level"          # 3.30% importance, -0.060 correlation
]


def load_raw_data(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load raw employee turnover data from CSV."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Place the employee turnover CSV at this path."
        )
    
    df = pd.read_csv(data_path)
    print(f"✓ Loaded data with shape: {df.shape}")
    return df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess the data using only selected important features:
    - Handle missing values
    - Select only top 7 most important features
    """
    df = df.copy()
    
    # Check for missing values
    missing_count = df.isnull().sum().sum()
    if missing_count > 0:
        print(f"⚠ Found {missing_count} missing values. Dropping rows with missing values.")
        df = df.dropna()
    
    # Ensure target column exists
    if "Employee_Turnover" not in df.columns:
        raise ValueError("Target column 'Employee_Turnover' not found in dataset")
    
    # Select only the most important features
    selected_cols = SELECTED_FEATURES + ["Employee_Turnover"]
    df_selected = df[selected_cols]
    
    print(f"✓ Selected {len(SELECTED_FEATURES)} most important features")
    print(f"✓ Preprocessed data shape: {df_selected.shape}")
    print(f"✓ Target distribution:\n{df_selected['Employee_Turnover'].value_counts()}")
    
    return df_selected


def prepare_train_test_data(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """
    Prepare training and testing data:
    - Separate features and target
    - Apply standard scaling
    - Split into train-test sets
    """
    # Separate features and target
    X = df.drop(columns=["Employee_Turnover"])
    y = df["Employee_Turnover"]
    
    feature_names = X.columns.tolist()
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"✓ Train set shape: {X_train_scaled.shape}")
    print(f"✓ Test set shape: {X_test_scaled.shape}")
    print(f"✓ Feature count: {len(feature_names)}")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, feature_names


def save_preprocessor(scaler: StandardScaler, feature_names: list[str]) -> None:
    """Save scaler and preprocessing metadata."""
    PREPROCESSOR_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, PREPROCESSOR_PATH)
    
    metadata = {
        "feature_names": feature_names,
        "selected_features": SELECTED_FEATURES,
        "feature_count": len(feature_names),
        "optimization_note": "Using only top 7 most important features (77.7% of total importance)"
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
    
    print(f"✓ Optimized scaler saved to {PREPROCESSOR_PATH}")
    print(f"✓ Optimized metadata saved to {METADATA_PATH}")


def save_processed_data(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> None:
    """Save processed data as compressed numpy arrays."""
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        PROCESSED_DATA_PATH,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
    )
    print(f"✓ Optimized processed data saved to {PROCESSED_DATA_PATH}")


def load_processed_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load processed data from saved numpy arrays."""
    if not PROCESSED_DATA_PATH.exists():
        raise FileNotFoundError(f"Processed data not found at {PROCESSED_DATA_PATH}")
    
    data = np.load(PROCESSED_DATA_PATH)
    return data["X_train"], data["X_test"], data["y_train"], data["y_test"]


def get_feature_names() -> list[str]:
    """Load feature names from metadata."""
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Metadata not found at {METADATA_PATH}")
    
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    
    return metadata["feature_names"]


def get_selected_features() -> list[str]:
    """Get the list of selected important features."""
    return SELECTED_FEATURES.copy()


if __name__ == "__main__":
    print("=" * 70)
    print("OPTIMIZED DATA PREPROCESSING (Top 7 Features)")
    print("=" * 70)
    
    print("Selected Features:")
    for i, feature in enumerate(SELECTED_FEATURES, 1):
        print(f"  {i}. {feature}")
    print()
    
    # Load and preprocess data
    df = load_raw_data()
    df = preprocess_data(df)
    
    # Prepare train-test split
    X_train, X_test, y_train, y_test, feature_names = prepare_train_test_data(df)
    
    # Save preprocessor and data
    scaler = StandardScaler()
    scaler.fit(X_train)
    save_preprocessor(scaler, feature_names)
    save_processed_data(X_train, X_test, y_train, y_test)
    
    print("\n✓ Optimized data preprocessing completed successfully!")
    print("✓ Now using only the 7 most important features for better predictions!")
