#!/usr/bin/env python3
# ============================================================
# app.py — Interactive Streamlit Dashboard
# Credit Card Fraud Detection Project
# ============================================================
"""
Interactive dashboard for exploring the Credit Card Fraud
Detection project results. Features:
  - Dataset overview & statistics
  - EDA visualizations (interactive Plotly)
  - Model performance comparison
  - Live fraud prediction
  - SHAP explainability
"""

import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# Page Config
# ============================================================

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for dark, premium styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global */
    .stApp {
        font-family: 'Inter', sans-serif;
        -webkit-font-smoothing: antialiased;
        -moz-osx-font-smoothing: grayscale;
        text-rendering: optimizeLegibility;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);
    }

    div[data-testid="stMetric"] label {
        color: #94a3b8 !important;
        font-size: 0.85rem !important;
    }

    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #f8fafc !important;
        font-weight: 600 !important;
    }

    /* Headers */
    h1, h2, h3 {
        font-family: 'Inter', sans-serif !important;
        font-weight: 700 !important;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
    }

    /* Info boxes */
    .insight-box {
        background: linear-gradient(135deg, #1e1b4b 0%, #312e81 100%);
        border-left: 4px solid #6366f1;
        border-radius: 8px;
        padding: 16px;
        margin: 12px 0;
        color: #e2e8f0;
    }

    .warning-box {
        background: linear-gradient(135deg, #451a03 0%, #78350f 100%);
        border-left: 4px solid #f59e0b;
        border-radius: 8px;
        padding: 16px;
        margin: 12px 0;
        color: #fef3c7;
    }

    .success-box {
        background: linear-gradient(135deg, #022c22 0%, #064e3b 100%);
        border-left: 4px solid #10b981;
        border-radius: 8px;
        padding: 16px;
        margin: 12px 0;
        color: #d1fae5;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Data Loading (Cached)
# ============================================================

@st.cache_data
def load_data():
    """Load the raw dataset."""
    path = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"
    if not path.exists():
        st.warning("Dataset not found locally. Generating synthetic data in memory for cloud deployment (this takes ~5 seconds)...")
        from scripts.generate_synthetic_data import generate_synthetic_creditcard_data
        return generate_synthetic_creditcard_data()
    return pd.read_csv(path)


@st.cache_resource
def load_model():
    """Load the best trained model."""
    path = PROJECT_ROOT / "models" / "best_model.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


# ============================================================
# Sidebar Navigation
# ============================================================

st.sidebar.markdown("# 🛡️ Fraud Detection")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    ["📊 Overview", "🔍 EDA Explorer", "🤖 Model Performance",
     "🎯 Live Prediction", "📋 About"],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    <div style='text-align: center; color: #94a3b8; font-size: 0.8rem;'>
        Credit Card Fraud Detection<br>
        Data Science Project
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# Page: Overview
# ============================================================

def page_overview():
    st.markdown("# 🛡️ Credit Card Fraud Detection Dashboard")
    st.markdown(
        "Real-time analytics and ML-powered fraud detection "
        "for credit card transactions."
    )

    df = load_data()

    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    n_fraud = (df["Class"] == 1).sum()
    n_legit = (df["Class"] == 0).sum()

    col1.metric("Total Transactions", f"{len(df):,}")
    col2.metric("Legitimate", f"{n_legit:,}", f"{n_legit/len(df)*100:.2f}%")
    col3.metric("Fraudulent", f"{n_fraud:,}", f"{n_fraud/len(df)*100:.3f}%")
    col4.metric("Imbalance Ratio", f"{n_legit//n_fraud}:1")

    st.markdown("---")

    # Two-column layout
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Class Distribution")
        fig = go.Figure(data=[
            go.Pie(
                labels=["Legitimate", "Fraudulent"],
                values=[n_legit, n_fraud],
                hole=0.55,
                marker=dict(colors=["#10b981", "#ef4444"],
                            line=dict(color="#0f172a", width=3)),
                textfont=dict(size=14),
                hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>"
                              "Percent: %{percent}<extra></extra>",
            )
        ])
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0f172a",
            plot_bgcolor="#0f172a",
            height=350,
            margin=dict(t=30, b=30, l=30, r=30),
            legend=dict(orientation="h", yanchor="bottom", y=-0.1, x=0.3),
            annotations=[dict(text=f"<b>{n_fraud/len(df)*100:.3f}%</b><br>Fraud",
                              font=dict(size=16, color="#ef4444"),
                              showarrow=False)],
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("### Amount Distribution")
        fig = make_subplots(rows=1, cols=1)
        fig.add_trace(go.Histogram(
            x=df[df["Class"] == 0]["Amount"], name="Legitimate",
            marker_color="#10b981", opacity=0.6, nbinsx=80,
        ))
        fig.add_trace(go.Histogram(
            x=df[df["Class"] == 1]["Amount"], name="Fraudulent",
            marker_color="#ef4444", opacity=0.8, nbinsx=40,
        ))
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0f172a",
            plot_bgcolor="#1e293b",
            barmode="overlay",
            xaxis_title="Amount ($)",
            yaxis_title="Count",
            xaxis_range=[0, 500],
            height=350,
            margin=dict(t=30, b=30),
            legend=dict(orientation="h", yanchor="bottom", y=-0.15),
        )
        st.plotly_chart(fig, use_container_width=True)

    # Dataset preview
    st.markdown("### 📋 Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True, height=300)

    # Summary statistics
    with st.expander("📊 Summary Statistics"):
        st.dataframe(df.describe().round(4), use_container_width=True)


# ============================================================
# Page: EDA Explorer
# ============================================================

def page_eda():
    st.markdown("# 🔍 Exploratory Data Analysis")

    df = load_data()
    df["Hour"] = (df["Time"] / 3600).astype(int) % 24

    tab1, tab2, tab3, tab4 = st.tabs([
        "⏰ Time Analysis", "💰 Amount Analysis",
        "🔗 Correlations", "📦 Feature Distributions"
    ])

    with tab1:
        st.markdown("### Transaction Patterns Over Time")

        col1, col2 = st.columns(2)
        with col1:
            hourly = df.groupby(["Hour", "Class"]).size().reset_index(name="Count")
            fig = px.bar(hourly, x="Hour", y="Count", color="Class",
                         color_discrete_map={0: "#10b981", 1: "#ef4444"},
                         barmode="group",
                         labels={"Class": "Transaction Type"},
                         title="Transactions by Hour of Day")
            fig.update_layout(template="plotly_dark",
                              paper_bgcolor="#0f172a",
                              plot_bgcolor="#1e293b",
                              height=400)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            hourly_fraud = df[df["Class"] == 1].groupby("Hour").size()
            hourly_total = df.groupby("Hour").size()
            fraud_rate = (hourly_fraud / hourly_total * 100).fillna(0).reset_index()
            fraud_rate.columns = ["Hour", "Fraud Rate (%)"]

            fig = px.line(fraud_rate, x="Hour", y="Fraud Rate (%)",
                          title="Fraud Rate by Hour",
                          markers=True)
            fig.update_traces(line_color="#ef4444", line_width=3,
                              marker_size=8)
            fig.update_layout(template="plotly_dark",
                              paper_bgcolor="#0f172a",
                              plot_bgcolor="#1e293b",
                              height=400)
            st.plotly_chart(fig, use_container_width=True)

        st.markdown(
            '<div class="insight-box">'
            '💡 <b>Insight:</b> Fraud rate tends to increase during '
            'low-activity hours (late night / early morning), suggesting '
            'fraudsters exploit periods with less monitoring.'
            '</div>',
            unsafe_allow_html=True,
        )

    with tab2:
        st.markdown("### Transaction Amount Analysis")

        col1, col2 = st.columns(2)
        with col1:
            fig = px.box(df, x="Class", y="Amount",
                         color="Class",
                         color_discrete_map={0: "#10b981", 1: "#ef4444"},
                         title="Amount by Class (Box Plot)",
                         labels={"Class": "Transaction Type"})
            fig.update_layout(template="plotly_dark",
                              paper_bgcolor="#0f172a",
                              plot_bgcolor="#1e293b",
                              height=400,
                              showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = px.histogram(df, x=np.log1p(df["Amount"]),
                               color="Class",
                               color_discrete_map={0: "#10b981", 1: "#ef4444"},
                               nbins=80, barmode="overlay", opacity=0.6,
                               title="Log-Amount Distribution",
                               labels={"x": "log(1 + Amount)"})
            fig.update_layout(template="plotly_dark",
                              paper_bgcolor="#0f172a",
                              plot_bgcolor="#1e293b",
                              height=400)
            st.plotly_chart(fig, use_container_width=True)

        # Amount stats
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Legitimate Transactions**")
            legit = df[df["Class"] == 0]["Amount"]
            st.write(f"- Mean: ${legit.mean():.2f}")
            st.write(f"- Median: ${legit.median():.2f}")
            st.write(f"- Max: ${legit.max():.2f}")
        with col2:
            st.markdown("**Fraudulent Transactions**")
            fraud = df[df["Class"] == 1]["Amount"]
            st.write(f"- Mean: ${fraud.mean():.2f}")
            st.write(f"- Median: ${fraud.median():.2f}")
            st.write(f"- Max: ${fraud.max():.2f}")

    with tab3:
        st.markdown("### Correlation Analysis")

        # Top correlations with Class
        corr = df.corr(numeric_only=True)
        target_corr = corr["Class"].drop("Class").sort_values()

        n_features = st.slider("Number of features to show", 5, 28, 15)

        top_n = pd.concat([target_corr.head(n_features // 2),
                           target_corr.tail(n_features // 2)])

        fig = go.Figure(go.Bar(
            x=top_n.values,
            y=top_n.index,
            orientation="h",
            marker=dict(
                color=top_n.values,
                colorscale="RdBu_r",
                cmin=-0.4, cmax=0.4,
                line=dict(color="#0f172a", width=1),
            ),
        ))
        fig.update_layout(
            title=f"Top {n_features} Features — Correlation with Fraud",
            template="plotly_dark",
            paper_bgcolor="#0f172a",
            plot_bgcolor="#1e293b",
            xaxis_title="Pearson Correlation",
            height=500,
            margin=dict(l=80),
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab4:
        st.markdown("### Feature Distributions")

        # Feature selector
        v_features = [f"V{i}" for i in range(1, 29)]
        selected = st.multiselect(
            "Select features to visualize",
            v_features + ["Amount", "Time"],
            default=["V14", "V12", "V10", "V4"],
        )

        if selected:
            n_cols = min(2, len(selected))
            for i in range(0, len(selected), n_cols):
                cols = st.columns(n_cols)
                for j in range(n_cols):
                    idx = i + j
                    if idx < len(selected):
                        feat = selected[idx]
                        with cols[j]:
                            fig = px.histogram(
                                df, x=feat, color="Class",
                                color_discrete_map={0: "#10b981", 1: "#ef4444"},
                                nbins=60, barmode="overlay", opacity=0.5,
                                title=f"{feat} Distribution",
                                marginal="box",
                            )
                            fig.update_layout(
                                template="plotly_dark",
                                paper_bgcolor="#0f172a",
                                plot_bgcolor="#1e293b",
                                height=350,
                            )
                            st.plotly_chart(fig, use_container_width=True)


# ============================================================
# Page: Model Performance
# ============================================================

def page_models():
    st.markdown("# 🤖 Model Performance")

    # Check for saved figures
    figures_dir = PROJECT_ROOT / "reports" / "figures"

    # Display saved plots if available
    plot_files = {
        "ROC Curves": "roc_curves.png",
        "Precision-Recall Curves": "pr_curves.png",
        "Model Comparison": "model_comparison.png",
        "Confusion Matrices": "confusion_matrices.png",
        "Feature Importance": "feature_importance.png",
        "SHAP Summary": "shap_summary.png",
    }

    available = {k: v for k, v in plot_files.items()
                 if (figures_dir / v).exists()}

    if available:
        st.markdown("### Evaluation Results")

        tab_names = list(available.keys())
        tabs = st.tabs(tab_names)

        for tab, (name, filename) in zip(tabs, available.items()):
            with tab:
                st.image(str(figures_dir / filename),
                         caption=name, use_container_width=True)
    else:
        st.markdown(
            '<div class="warning-box">'
            '⚠️ <b>No evaluation results found.</b><br>'
            'Run the Jupyter notebook or the pipeline scripts to generate '
            'model evaluation results and visualizations.'
            '</div>',
            unsafe_allow_html=True,
        )

        st.markdown("### Expected Model Performance")
        st.markdown("""
        After training, expect results similar to:

        | Model | Precision | Recall | F1 Score | PR-AUC |
        |-------|-----------|--------|----------|--------|
        | Logistic Regression | ~0.85 | ~0.60 | ~0.70 | ~0.75 |
        | Decision Tree | ~0.75 | ~0.75 | ~0.75 | ~0.70 |
        | Random Forest | ~0.93 | ~0.78 | ~0.85 | ~0.85 |
        | **XGBoost** | **~0.95** | **~0.82** | **~0.88** | **~0.88** |
        | SVM (Linear) | ~0.82 | ~0.62 | ~0.71 | ~0.73 |
        """)


# ============================================================
# Page: Live Prediction
# ============================================================

def page_prediction():
    st.markdown("# 🎯 Live Fraud Prediction")
    st.markdown("Enter transaction details to predict fraud probability.")

    model = load_model()

    if model is None:
        st.markdown(
            '<div class="warning-box">'
            '⚠️ <b>No trained model found.</b><br>'
            'Run the training pipeline first to enable live predictions.'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    st.markdown("---")

    # Input form
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### Transaction Info")
        amount = st.number_input("Amount ($)", min_value=0.0,
                                 max_value=30000.0, value=150.0, step=10.0)
        time_val = st.number_input("Time (seconds)", min_value=0,
                                   max_value=172800, value=50000, step=1000)

    with col2:
        st.markdown("### PCA Features (V1-V14)")
        v_features_1 = {}
        for i in range(1, 15):
            v_features_1[f"V{i}"] = st.number_input(
                f"V{i}", min_value=-30.0, max_value=30.0, value=0.0,
                step=0.1, key=f"v{i}",
            )

    with col3:
        st.markdown("### PCA Features (V15-V28)")
        v_features_2 = {}
        for i in range(15, 29):
            v_features_2[f"V{i}"] = st.number_input(
                f"V{i}", min_value=-30.0, max_value=30.0, value=0.0,
                step=0.1, key=f"v{i}",
            )

    st.markdown("---")

    if st.button("🔍 Predict Fraud", type="primary", use_container_width=True):
        # Build feature vector
        features = {"Time": time_val}
        features.update(v_features_1)
        features.update(v_features_2)
        features["Amount"] = amount

        # Add engineered features
        hour = (time_val / 3600) % 24
        features["Hour_Sin"] = np.sin(2 * np.pi * hour / 24)
        features["Hour_Cos"] = np.cos(2 * np.pi * hour / 24)
        features["Amount_Log"] = np.log1p(amount)
        if amount <= 5:
            features["Amount_Bin"] = 0
        elif amount <= 25:
            features["Amount_Bin"] = 1
        elif amount <= 100:
            features["Amount_Bin"] = 2
        elif amount <= 500:
            features["Amount_Bin"] = 3
        else:
            features["Amount_Bin"] = 4

        top_v = ["V1", "V3", "V4", "V7", "V10", "V12", "V14", "V16", "V17"]
        features["V_Magnitude"] = np.sqrt(sum(features[v] ** 2 for v in top_v))
        features["V14_V12"] = features["V14"] * features["V12"]
        features["V4_V11"] = features["V4"] * features["V11"]

        # Create DataFrame
        input_df = pd.DataFrame([features])

        try:
            # Predict
            if hasattr(model, "predict_proba"):
                prob = model.predict_proba(input_df)[:, 1][0]
            else:
                prob = model.predict(input_df)[0]

            prediction = "🚨 FRAUDULENT" if prob > 0.5 else "✅ LEGITIMATE"
            color = "#ef4444" if prob > 0.5 else "#10b981"

            # Display result
            st.markdown("### Prediction Result")

            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                st.markdown(
                    f'<div style="text-align:center; padding:30px; '
                    f'background:linear-gradient(135deg, #1e293b, #0f172a); '
                    f'border:2px solid {color}; border-radius:16px;">'
                    f'<h2 style="color:{color}; margin:0;">{prediction}</h2>'
                    f'<p style="color:#94a3b8; font-size:1.2rem; margin:10px 0 0;">'
                    f'Fraud Probability: <b style="color:{color}">'
                    f'{prob*100:.2f}%</b></p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            # Probability gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                title={"text": "Fraud Risk Score", "font": {"size": 20}},
                number={"suffix": "%", "font": {"size": 36}},
                gauge=dict(
                    axis=dict(range=[0, 100], tickwidth=2),
                    bar=dict(color=color),
                    bgcolor="#1e293b",
                    steps=[
                        dict(range=[0, 30], color="#022c22"),
                        dict(range=[30, 70], color="#78350f"),
                        dict(range=[70, 100], color="#7f1d1d"),
                    ],
                    threshold=dict(
                        line=dict(color="white", width=3),
                        thickness=0.8, value=50,
                    ),
                ),
            ))
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0f172a",
                height=300,
                margin=dict(t=60, b=30),
            )
            st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.info("The model may require different input features. "
                    "Make sure the model was trained with the same feature set.")


# ============================================================
# Page: About
# ============================================================

def page_about():
    st.markdown("# 📋 About This Project")

    st.markdown("""
    ## Credit Card Fraud Detection

    This project demonstrates an **end-to-end data science pipeline** for
    detecting fraudulent credit card transactions using machine learning.

    ### 📊 Dataset
    - **Source:** Kaggle ULB Credit Card Fraud Detection (or synthetic equivalent)
    - **Size:** 284,807 transactions over 2 days
    - **Fraud Rate:** ~0.17% (highly imbalanced)
    - **Features:** 28 PCA-transformed features (V1-V28), Time, Amount

    ### 🤖 Models Trained
    1. **Logistic Regression** — Baseline linear model
    2. **Decision Tree** — Interpretable tree classifier
    3. **Random Forest** — Ensemble of 200 decision trees
    4. **XGBoost** — Gradient boosting (typically best performer)
    5. **SVM (Linear)** — Support vector machine with Platt scaling

    ### 🔧 Key Techniques
    - **SMOTE-Tomek** for handling class imbalance
    - **RobustScaler** for outlier-resistant feature scaling
    - **SHAP** for model explainability
    - **PR-AUC** as primary evaluation metric

    ### 📁 Project Structure
    ```
    ├── data/raw/                  # Raw dataset
    ├── data/processed/            # Processed dataset
    ├── notebooks/                 # Jupyter notebook
    ├── src/                       # Source modules
    ├── models/                    # Saved models
    ├── reports/figures/           # Visualizations
    ├── dashboard/                 # This Streamlit app
    └── README.md                  # Documentation
    ```

    ### 👤 Author
    Built as a professional Data Science portfolio project.
    """)


# ============================================================
# Router
# ============================================================

if page == "📊 Overview":
    page_overview()
elif page == "🔍 EDA Explorer":
    page_eda()
elif page == "🤖 Model Performance":
    page_models()
elif page == "🎯 Live Prediction":
    page_prediction()
elif page == "📋 About":
    page_about()
