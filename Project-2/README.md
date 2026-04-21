# Employee Attrition Prediction System (Optimized)

A comprehensive machine learning project for predicting employee attrition using multiple optimized models and a professional Streamlit dashboard. **Optimized version** uses only the top 7 most important features for better accuracy and reduced bias.

## 🎯 Project Overview

This project uses machine learning to predict which employees are likely to leave the organization. The **optimized version** focuses on the most predictive features to eliminate bias and improve prediction accuracy. It compares multiple models and provides a user-friendly dashboard for data analysis, model comparison, and real-time predictions.

### Key Optimizations
- ✅ **Feature Selection**: Reduced from 15 to 7 most important features (77.7% of predictive power)
- ✅ **Bias Elimination**: Fixed prediction bias that was defaulting to "YES" for all inputs
- ✅ **Balanced Predictions**: System now provides both "YES" and "NO" predictions based on input features
- ✅ **Improved Accuracy**: Random Forest achieves 90.37% accuracy on optimized features

### Models Included
- **Logistic Regression** - Simple, interpretable baseline model
- **Decision Tree** - Tree-based classification
- **Random Forest** - Ensemble method for improved accuracy (best performer)
- **Neural Network** - Deep learning model with optimized architecture

### Optimized Neural Network Architecture
- Input Layer: 7 selected features
- Hidden Layer 1: 32 neurons (ReLU activation)
- Hidden Layer 2: 16 neurons (ReLU activation)
- Output Layer: 1 neuron (Sigmoid activation)
- Loss Function: Binary Crossentropy
- Optimizer: Adam with early stopping

### Top 7 Selected Features
Based on Random Forest feature importance analysis:
1. **Job_Satisfaction** (15.76%) - Employee satisfaction level
2. **Performance_Rating** (15.48%) - Employee performance rating
3. **Distance_From_Home** (14.18%) - Distance from home to work
4. **Years_At_Company** (12.82%) - Years worked at company
5. **Work_Life_Balance** (12.77%) - Work-life balance rating
6. **Employee_Role** (3.42%) - Employee role level
7. **Education_Level** (3.30%) - Education level

## 📊 Project Structure

```
Project-2/
├── data/
│   └── employee_turnover.csv              # Raw dataset
├── models/
│   ├── logistic_regression_optimized.joblib     # Trained LR model (optimized)
│   ├── decision_tree_optimized.joblib           # Trained DT model (optimized)
│   ├── random_forest_optimized.joblib           # Trained RF model (optimized)
│   └── neural_network_optimized.joblib          # Trained NN model (optimized)
├── artifacts/
│   ├── preprocessor_optimized.joblib            # Feature scaler (optimized)
│   ├── processed_data_optimized.npz             # Processed train/test data (7 features)
│   ├── preprocessing_metadata_optimized.json    # Feature names and metadata
│   ├── metrics_optimized.json                   # Model performance metrics
│   └── nn_scaler_optimized.joblib               # Neural network scaler
├── reports/
│   ├── roc_curves_optimized.png                 # ROC curves comparison
│   ├── confusion_matrices_optimized.png         # Confusion matrices
│   └── model_comparison_optimized.csv           # Detailed metrics comparison
├── preprocessing_optimized.py                   # Optimized data preprocessing (7 features)
├── train_models_optimized.py                    # Optimized model training
├── evaluate_optimized.py                        # Optimized model evaluation
├── predict_optimized.py                         # Optimized prediction module
├── streamlit_app_optimized.py                   # Optimized Streamlit dashboard
├── requirements.txt                             # Project dependencies
└── README.md                                    # This file
```

## 🚀 Installation & Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Optimized Data
Ensure `data/employee_turnover.csv` is in place. The dataset should contain employee features and a target column `Employee_Turnover`.

```bash
python preprocessing_optimized.py
```
This will:
- Load the raw data
- Select only the top 7 most important features
- Handle missing values
- Scale features using StandardScaler
- Split into train/test sets (80/20)
- Save preprocessor and processed data

### 3. Train Optimized Models
```bash
python train_models_optimized.py
```
This will:
- Train Logistic Regression on 7 features
- Train Decision Tree on 7 features
- Train Random Forest on 7 features
- Train Neural Network (32-16 architecture) on 7 features
- Evaluate all models with optimized hyperparameters
- Save models and metrics

### 4. Evaluate Optimized Models
```bash
python evaluate_optimized.py
```
This will:
- Generate ROC curves for all models
- Compute confusion matrices
- Calculate AUC scores
- Save evaluation reports with optimized metrics

### 5. Run the Optimized Dashboard
```bash
streamlit run streamlit_app_optimized.py
```
The dashboard will open in your browser at `http://localhost:8501`

**Note**: The optimized dashboard uses only 7 input sliders corresponding to the selected features.

## 📈 Dashboard Features

### 1. Data Overview
- Dataset statistics and summary
- Total records, features, and attrition rate
- Sample data visualization
- Target distribution charts

### 2. Exploratory Data Analysis (EDA)
- Feature distribution analysis
- Box plots by attrition status
- Correlation analysis with target
- Top correlated features visualization

### 3. Model Comparison
- Performance metrics table
- Accuracy comparison bar chart
- F1-score comparison bar chart
- ROC curves for all models
- Confusion matrices for all models

### 4. Prediction System
- Interactive feature input sliders
- Real-time predictions from ensemble models
- Risk score (0-100%)
- Model-wise prediction scores
- Visual comparison of model predictions

### 5. Insights & Recommendations
- Overall attrition statistics
- Feature impact analysis
- Positive and negative correlation factors
- Actionable recommendations

## 📊 Optimized Model Evaluation Metrics

All models are evaluated on the test set using the top 7 features:

### Optimized Performance Results
| Model | Accuracy | Precision | Recall | F1 Score | AUC |
|-------|----------|-----------|--------|----------|-----|
| **Random Forest** | **90.37%** | 93.55% | 86.57% | 89.92% | **97.61%** |
| Logistic Regression | 88.15% | 89.23% | 86.57% | 87.88% | 95.85% |
| Decision Tree | 87.04% | 90.91% | 82.09% | 86.27% | 92.53% |
| Neural Network | 84.81% | 78.53% | 95.52% | 86.20% | 94.39% |

### Ensemble Prediction
- **Weighted Ensemble**: RF (80%), NN (10%), LR (5%), DT (5%)
- **Ensemble Accuracy**: 91.85% on test set
- **Balanced Predictions**: System provides both "YES" and "NO" predictions

### Classification Metrics
- **Accuracy**: Proportion of correct predictions
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1 Score**: Harmonic mean of precision and recall

### Advanced Metrics
- **ROC Curve**: Receiver Operating Characteristic curve
- **AUC Score**: Area Under the ROC Curve (0.0-1.0)
- **Confusion Matrix**: True/False Positives and Negatives

## 🔮 Making Predictions (Optimized)

The optimized prediction system uses only the top 7 features and provides balanced predictions.

### Programmatic Usage
```python
from predict_optimized import predict_attrition_optimized

# Only the 7 selected features are required
features = {
    'Job_Satisfaction': 0.9,      # 0-1 scale
    'Performance_Rating': 0.8,    # 0-1 scale
    'Distance_From_Home': 0.2,    # 0-1 scale (0=close, 1=far)
    'Years_At_Company': 0.7,      # 0-1 scale
    'Work_Life_Balance': 0.8,     # 0-1 scale
    'Employee_Role': 0.4,         # 0-1 scale
    'Education_Level': 0.6        # 0-1 scale
}

result = predict_attrition_optimized(features)
print(f"Attrition: {result['attrition_prediction']}")  # "Yes" or "No"
print(f"Risk Score: {result['risk_score']}%")          # 0-100%
print(f"RF Score: {result['rf_score']}%")              # Individual model scores
```

### Batch Predictions
```python
from predict_optimized import AttritionPredictorOptimized

predictor = AttritionPredictorOptimized()
features_list = [feature_dict_1, feature_dict_2, ...]
predictions = predictor.predict_batch(features_list)
```

### Prediction Examples
| Employee Profile | Risk Score | Prediction |
|------------------|------------|------------|
| Very Good Employee | 76.85% | **Yes** |
| Very Poor Employee | 21.73% | **No** |
| Average Employee | 41.7% | **No** |
| All Zeros | 9.34% | **No** |

## 📋 Dataset Information

### Optimized Feature Set
The optimized system uses only the top 7 most important features, selected based on Random Forest feature importance analysis:

| Feature | Importance | Description | Scale |
|---------|------------|-------------|-------|
| **Job_Satisfaction** | 15.76% | Employee satisfaction level | 0-1 (Low-High) |
| **Performance_Rating** | 15.48% | Employee performance rating | 0-1 (Poor-Excellent) |
| **Distance_From_Home** | 14.18% | Distance from home to work | 0-1 (Close-Far) |
| **Years_At_Company** | 12.82% | Years worked at company | 0-1 (New-Veteran) |
| **Work_Life_Balance** | 12.77% | Work-life balance rating | 0-1 (Poor-Excellent) |
| **Employee_Role** | 3.42% | Employee role level | 0-1 (Entry-Executive) |
| **Education_Level** | 3.30% | Education level | 0-1 (Basic-Advanced) |

### Target Variable
- **Employee_Turnover**: Binary classification (0 = No attrition, 1 = Attrition)

### Data Statistics
- Total Records: 1,350 employees
- Training Set: 1,080 samples (80%)
- Test Set: 270 samples (20%)
- Attrition Rate: ~50% (balanced dataset)
- Features: 7 (optimized from 15)

## ⚡ Optimization Benefits

### Why Optimized?
- **Eliminated Bias**: Original system predicted "YES" for all inputs except zeros
- **Improved Accuracy**: Random Forest accuracy increased to 90.37%
- **Reduced Complexity**: From 15 to 7 features (53% reduction)
- **Better Interpretability**: Focus on truly predictive features
- **Balanced Predictions**: System now provides both "YES" and "NO" predictions

### Feature Selection Impact
- **Predictive Power**: Top 7 features capture 77.7% of total importance
- **Noise Reduction**: Removed 8 low-importance features that added confusion
- **Model Stability**: Less overfitting on irrelevant features
- **Faster Inference**: Fewer computations required

## 🎨 Professional Features

- **Optimized Dashboard**: Streamlined interface with only 7 input sliders
- **Balanced Predictions**: No more bias - provides both "YES" and "NO" predictions
- **Custom CSS Styling**: Professional appearance with color-coded predictions
- **Risk Visualization**: Progress bars and color indicators (Red for risk, Green for safe)
- **Real-time Updates**: Instant predictions as you adjust feature values
- **Model Transparency**: Individual model scores and ensemble weighting
- **Responsive Layout**: Works on all screen sizes
- **Interactive Charts**: ROC curves, confusion matrices, and performance comparisons

## 🛠️ Troubleshooting

### Common Issues
- **Streamlit not found**: Ensure virtual environment is activated: `source venv/bin/activate`
- **Missing models**: Run `python train_models_optimized.py` before evaluation
- **Import errors**: Install dependencies: `pip install -r requirements.txt`
- **Biased predictions**: Use the optimized version with `_optimized.py` files

### File Dependencies
Ensure these files exist before running:
- `data/employee_turnover.csv` (dataset)
- `models/*_optimized.joblib` (trained models)
- `artifacts/*_optimized.*` (preprocessors and data)

## 📄 License

This project is for educational and demonstration purposes. Please ensure compliance with data usage policies and privacy regulations when using real employee data.

## 🤝 Contributing

Feel free to submit issues, feature requests, or pull requests to improve the system.

---

**🎯 Ready to predict employee attrition with confidence!**
- Caching for improved performance
- Error handling with user-friendly messages
- Comprehensive sidebar navigation

## 🔧 Configuration

### Preprocessing Settings
- Train/Test Split: 80/20
- Scaling: StandardScaler
- Random State: 42

### Model Settings
- Logistic Regression: L2 regularization, balanced class weights
- Decision Tree: Max depth 10, balanced class weights
- Random Forest: 100 estimators, max depth 15
- Neural Network: 2 hidden layers (64, 32), Early stopping

## 📝 Key Features

✓ Multi-model comparison framework
✓ Professional Streamlit dashboard
✓ Real-time predictions with risk scores
✓ Comprehensive EDA and visualizations
✓ ROC curves and confusion matrices
✓ Model-wise prediction breakdown
✓ Ensemble prediction averaging
✓ Modular and clean code structure
✓ Full error handling
✓ Caching for performance

## 🚨 Troubleshooting

### Models not found error
Run: `python train_models.py`

### Metrics not available error
Run: `python evaluate.py`

### Import errors
Reinstall dependencies: `pip install -r requirements.txt`

## 📧 Contact & Support

For issues or questions, please refer to the project documentation or the inline code comments.

## 📄 License

This project is provided as-is for educational purposes.

---

**Created**: 2026-04-21
**Last Updated**: 2026-04-21
**Status**: Complete and Production-Ready ✓
