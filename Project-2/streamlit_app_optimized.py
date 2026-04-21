"""
Optimized Streamlit Dashboard for Employee Attrition Prediction
Uses only the top 7 most important features for better predictions
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from predict_optimized import predict_attrition_optimized, get_prediction_features
from preprocessing_optimized import load_raw_data, get_selected_features

PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
REPORTS_DIR = PROJECT_DIR / "reports"
METRICS_PATH = ARTIFACTS_DIR / "metrics_optimized.json"


# Page Configuration
st.set_page_config(
    page_title="Employee Attrition Prediction (Optimized)",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for professional styling
st.markdown(
    """
    <style>
    .main {
        padding-top: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
    }
    .prediction-yes {
        background-color: #ffcccc;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #ff6b6b;
    }
    .prediction-no {
        background-color: #ccffcc;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #51cf66;
    }
    .feature-card {
    color : #000000;
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        border-left: 3px solid #1f77b4;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data() -> pd.DataFrame:
    """Load raw data."""
    return load_raw_data()


@st.cache_data
def load_metrics() -> dict:
    """Load optimized model metrics."""
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def render_data_overview(df: pd.DataFrame):
    """Render Data Overview section."""
    st.header("📋 Data Overview")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Records", len(df))
    with col2:
        st.metric("Selected Features", 7)
    with col3:
        attrition_rate = (df["Employee_Turnover"].sum() / len(df) * 100)
        st.metric("Attrition Rate", f"{attrition_rate:.2f}%")
    
    st.divider()
    
    st.subheader("Selected Top 7 Features")
    selected_features = get_selected_features()
    
    col1, col2 = st.columns(2)
    for i, feature in enumerate(selected_features):
        if i < 4:
            col = col1
        else:
            col = col2
        
        with col:
            st.markdown(
                f"""
                <div class="feature-card">
                <strong>{i+1}. {feature.replace('_', ' ')}</strong>
                </div>
                """,
                unsafe_allow_html=True,
            )
    
    st.subheader("Dataset Statistics")
    st.dataframe(df.describe(), use_container_width=True)
    
    st.subheader("Target Distribution")
    attrition_counts = df["Employee_Turnover"].value_counts()
    col1, col2 = st.columns(2)
    
    with col1:
        fig, ax = plt.subplots(figsize=(6, 4))
        colors = ["#51cf66", "#ff6b6b"]
        ax.pie(attrition_counts, labels=["No Attrition", "Attrition"], autopct="%1.1f%%", colors=colors, startangle=90)
        ax.set_title("Employee Attrition Distribution", fontweight="bold")
        st.pyplot(fig)
    
    with col2:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(["No Attrition", "Attrition"], attrition_counts.values, color=colors)
        ax.set_ylabel("Count")
        ax.set_title("Attrition Counts", fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        st.pyplot(fig)


def render_eda(df: pd.DataFrame):
    """Render Exploratory Data Analysis section."""
    st.header("📈 Exploratory Data Analysis (Top Features)")
    
    selected_features = get_selected_features()
    
    # Feature distribution analysis
    st.subheader("Feature Distributions")
    selected_feature = st.selectbox("Select a feature to analyze:", selected_features)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write(f"**Distribution of {selected_feature.replace('_', ' ')}**")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(df[selected_feature], bins=20, color="#1f77b4", alpha=0.7, edgecolor="black")
        ax.set_xlabel(selected_feature.replace('_', ' '))
        ax.set_ylabel("Frequency")
        ax.set_title(f"Distribution", fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        st.pyplot(fig)
    
    with col2:
        st.write(f"**{selected_feature.replace('_', ' ')} by Attrition**")
        fig, ax = plt.subplots(figsize=(6, 4))
        df.boxplot(column=selected_feature, by="Employee_Turnover", ax=ax)
        ax.set_xlabel("Employee Turnover (0=No, 1=Yes)")
        ax.set_ylabel(selected_feature.replace('_', ' '))
        ax.set_title("By Attrition Status", fontweight="bold")
        plt.suptitle("")
        st.pyplot(fig)
    
    # Correlation analysis
    st.subheader("Feature Correlations with Attrition")
    fig, ax = plt.subplots(figsize=(10, 6))
    correlations = df.corr()["Employee_Turnover"].drop("Employee_Turnover")
    correlations = correlations[selected_features]  # Only show selected features
    
    colors = ["#ff6b6b" if x > 0 else "#1f77b4" for x in correlations.values]
    ax.barh(range(len(correlations)), correlations.values, color=colors)
    ax.set_yticks(range(len(correlations)))
    ax.set_yticklabels([f.replace('_', ' ') for f in correlations.index])
    ax.set_xlabel("Correlation Coefficient")
    ax.set_title("Top Features Correlation with Attrition", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    st.pyplot(fig)


def render_model_comparison(metrics: dict):
    """Render Model Comparison section."""
    st.header("🤖 Model Comparison")
    
    if not metrics:
        st.warning("No metrics available. Please run train_models_optimized.py first.")
        return
    
    st.info("🎯 **Optimization**: Models trained on only the top 7 most important features (77.7% of total importance)")
    
    # Metrics table
    st.subheader("Performance Metrics")
    metrics_df = pd.DataFrame(metrics).T
    st.dataframe(metrics_df, use_container_width=True)
    
    # Bar chart comparison
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Accuracy Comparison")
        fig, ax = plt.subplots(figsize=(7, 4))
        accuracy_data = metrics_df["Accuracy"] if "Accuracy" in metrics_df.columns else pd.Series()
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
        ax.bar(range(len(accuracy_data)), accuracy_data.values, color=colors)
        ax.set_xticks(range(len(accuracy_data)))
        ax.set_xticklabels(accuracy_data.index, rotation=45, ha="right")
        ax.set_ylabel("Accuracy")
        ax.set_title("Model Accuracy Comparison", fontweight="bold")
        ax.set_ylim([0, 1])
        ax.grid(axis="y", alpha=0.3)
        for i, v in enumerate(accuracy_data.values):
            ax.text(i, v + 0.02, f"{v:.3f}", ha="center", va="bottom")
        st.pyplot(fig)
    
    with col2:
        st.subheader("F1-Score Comparison")
        fig, ax = plt.subplots(figsize=(7, 4))
        f1_data = metrics_df["F1 Score"] if "F1 Score" in metrics_df.columns else pd.Series()
        ax.bar(range(len(f1_data)), f1_data.values, color=colors)
        ax.set_xticks(range(len(f1_data)))
        ax.set_xticklabels(f1_data.index, rotation=45, ha="right")
        ax.set_ylabel("F1 Score")
        ax.set_title("Model F1-Score Comparison", fontweight="bold")
        ax.set_ylim([0, 1])
        ax.grid(axis="y", alpha=0.3)
        for i, v in enumerate(f1_data.values):
            ax.text(i, v + 0.02, f"{v:.3f}", ha="center", va="bottom")
        st.pyplot(fig)
    
    # Load and display ROC curves
    roc_path = REPORTS_DIR / "roc_curves_optimized.png"
    if roc_path.exists():
        st.subheader("ROC Curves")
        st.image(str(roc_path), use_column_width=True)
    
    # Load and display confusion matrices
    cm_path = REPORTS_DIR / "confusion_matrices_optimized.png"
    if cm_path.exists():
        st.subheader("Confusion Matrices")
        st.image(str(cm_path), use_column_width=True)


def render_prediction():
    """Render Prediction section with only selected features."""
    st.header("🔮 Make Prediction (Optimized)")
    
    st.info("🎯 **Optimization**: Using only the 7 most important features for accurate predictions")
    
    selected_features = get_prediction_features()
    
    # Create input fields for only the selected features
    features = {}
    
    # Feature descriptions for better UX
    feature_descriptions = {
        "Job_Satisfaction": "Employee's satisfaction level (0=Very Low, 1=Very High)",
        "Performance_Rating": "Employee's performance rating (0=Poor, 1=Excellent)",
        "Distance_From_Home": "Distance from home to work (0=Very Close, 1=Very Far)",
        "Years_At_Company": "Years worked at company (0=New, 1=Veteran)",
        "Work_Life_Balance": "Work-life balance rating (0=Poor, 1=Excellent)",
        "Employee_Role": "Employee's role level (0=Entry, 1=Executive)",
        "Education_Level": "Education level (0=Basic, 1=Advanced)"
    }
    
    st.subheader("Employee Features")
    
    # Create sliders in two columns
    col1, col2 = st.columns(2)
    
    for idx, feature in enumerate(selected_features):
        if idx % 2 == 0:
            col = col1
        else:
            col = col2
        
        with col:
            display_name = feature.replace('_', ' ')
            features[feature] = st.slider(
                f"{display_name}",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.01,
                help=feature_descriptions.get(feature, "")
            )
    
    # Make prediction
    if st.button("🎯 Predict Attrition", type="primary", use_container_width=True):
        try:
            prediction = predict_attrition_optimized(features)
            
            st.divider()
            st.subheader("Prediction Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if prediction["attrition_prediction"] == "Yes":
                    st.markdown(
                        f"""
                        <div class="prediction-yes">
                        <h3>⚠️ Attrition Risk: YES</h3>
                        <p>This employee is at risk of leaving.</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="prediction-no">
                        <h3>✓ Attrition Risk: NO</h3>
                        <p>This employee is likely to stay.</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            
            with col2:
                st.metric("Risk Score", f"{prediction['risk_score']}%")
                
                # Progress bar for risk
                risk_value = prediction['risk_score'] / 100
                st.progress(risk_value)
            
            st.subheader("Model-wise Risk Scores")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Logistic Regression", f"{prediction['lr_score']}%")
            with col2:
                st.metric("Decision Tree", f"{prediction['dt_score']}%")
            with col3:
                st.metric("Random Forest", f"{prediction['rf_score']}%")
            with col4:
                st.metric("Neural Network", f"{prediction['nn_score']}%")
            
            # Visualization of model predictions
            st.subheader("Model Predictions")
            fig, ax = plt.subplots(figsize=(8, 5))
            models = ["LR", "DT", "RF", "NN"]
            scores = [
                prediction['lr_score'],
                prediction['dt_score'],
                prediction['rf_score'],
                prediction['nn_score'],
            ]
            colors = ["#ff6b6b" if s > 50 else "#51cf66" for s in scores]
            ax.bar(models, scores, color=colors)
            ax.axhline(y=50, color="red", linestyle="--", linewidth=2, label="Decision Threshold")
            ax.set_ylabel("Risk Score (%)")
            ax.set_title("Model-wise Risk Predictions", fontweight="bold")
            ax.set_ylim([0, 100])
            ax.legend()
            ax.grid(axis="y", alpha=0.3)
            for i, v in enumerate(scores):
                ax.text(i, v + 2, f"{v:.1f}%", ha="center", va="bottom")
            st.pyplot(fig)
            
        except Exception as e:
            st.error(f"Prediction error: {str(e)}")
            st.info("Please ensure all feature values are provided.")


def render_insights(df: pd.DataFrame):
    """Render Insights section."""
    st.header("💡 Insights & Recommendations")
    
    # Key insights
    st.subheader("Key Insights")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        avg_attrition = df["Employee_Turnover"].mean() * 100
        st.metric("Overall Attrition Rate", f"{avg_attrition:.2f}%")
    
    with col2:
        total_employees = len(df)
        st.metric("Total Employees", total_employees)
    
    with col3:
        employees_at_risk = df[df["Employee_Turnover"] == 1].shape[0]
        st.metric("Employees at Risk", employees_at_risk)
    
    st.divider()
    
    # Feature importance
    st.subheader("Top 7 Predictive Features")
    selected_features = get_selected_features()
    
    # Show feature importance if available
    try:
        from predict_optimized import AttritionPredictorOptimized
        predictor = AttritionPredictorOptimized()
        importance = predictor.get_feature_importance()
        
        if importance:
            fig, ax = plt.subplots(figsize=(10, 6))
            features = list(importance.keys())
            values = list(importance.values())
            colors = ["#1f77b4"] * len(features)
            ax.barh(range(len(features)), values, color=colors)
            ax.set_yticks(range(len(features)))
            ax.set_yticklabels([f.replace('_', ' ') for f in features])
            ax.set_xlabel("Importance Score")
            ax.set_title("Feature Importance (Random Forest)", fontweight="bold")
            ax.grid(axis="x", alpha=0.3)
            st.pyplot(fig)
    except:
        # Fallback: show selected features
        st.write("**Selected Features:**")
        for i, feature in enumerate(selected_features, 1):
            st.write(f"{i}. {feature.replace('_', ' ')}")
    
    st.divider()
    
    st.subheader("Optimization Benefits")
    st.markdown("""
    ✅ **Reduced Features**: From 15 to 7 most important features  
    ✅ **Better Accuracy**: Models focus on predictive features only  
    ✅ **Less Overfitting**: Removed noise from low-importance features  
    ✅ **Faster Predictions**: Fewer computations required  
    ✅ **Clearer Insights**: Focus on what actually matters  
    """)
    
    st.subheader("Recommendations")
    st.markdown("""
    1. **Monitor Key Factors**: Focus on Job Satisfaction, Performance, and Work-Life Balance
    2. **Address Distance Issues**: Consider remote work options for employees far from office
    3. **Retention Programs**: Target new employees and those with poor work-life balance
    4. **Performance Management**: Regular performance reviews and feedback
    5. **Career Development**: Provide clear growth paths and skill development opportunities
    """)


# Sidebar Navigation
with st.sidebar:
    st.title("🎯 Navigation")
    
    page = st.radio(
        "Select a page:",
        options=[
            "Data Overview",
            "EDA",
            "Model Comparison",
            "Prediction",
            "Insights",
        ],
        label_visibility="collapsed",
    )
    
    st.divider()
    st.markdown("**Optimization Info**")
    st.markdown("""
    🎯 **Optimized System**
    - Top 7 features only
    - 77.7% of total importance
    - Better prediction accuracy
    - Reduced complexity
    """)
    
    st.markdown("**About**")
    st.markdown("""
    Optimized employee attrition prediction using machine learning with feature selection.
    """)


# Main Content
try:
    df = load_data()
    metrics = load_metrics()
    
    if page == "Data Overview":
        render_data_overview(df)
    elif page == "EDA":
        render_eda(df)
    elif page == "Model Comparison":
        render_model_comparison(metrics)
    elif page == "Prediction":
        render_prediction()
    elif page == "Insights":
        render_insights(df)

except Exception as e:
    st.error(f"Error loading application: {str(e)}")
    st.info("Please run the optimized setup commands:")
    st.code("""
    python preprocessing_optimized.py
    python train_models_optimized.py
    streamlit run streamlit_app_optimized.py
    """)
