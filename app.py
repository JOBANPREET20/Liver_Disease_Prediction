import json
import os
import pickle

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from streamlit_option_menu import option_menu

st.set_page_config(
    page_title="Liver Disease Prediction",
    page_icon="🩸",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "saved_models", "model.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "saved_models", "metrics.json")
DATA_PATH = os.path.join(BASE_DIR, "dataset", "liver_patient.csv")

TASK = "classification"
TARGET = "Liver_Disease"
POSITIVE_TEXT = 'Liver disease is LIKELY ⚠️'
NEGATIVE_TEXT = 'Liver disease is UNLIKELY ✅'
POSITIVE_IS_GOOD = False
PROBA_LABEL = 'Liver disease probability'

# Input form definition: one entry per model feature.
FEATURES = [
    {
        "name": "Age",
        "label": "Age",
        "type": "number",
        "min": 4,
        "max": 90,
        "value": 45,
        "step": 1
    },
    {
        "name": "Gender",
        "label": "Gender",
        "type": "select",
        "options": [
            "Female",
            "Male"
        ],
        "index": 1
    },
    {
        "name": "Total_Bilirubin",
        "label": "Total Bilirubin (mg/dL)",
        "type": "number",
        "min": 0.4,
        "max": 75.0,
        "value": 1.0,
        "step": 0.1,
        "format": "%.1f"
    },
    {
        "name": "Direct_Bilirubin",
        "label": "Direct Bilirubin (mg/dL)",
        "type": "number",
        "min": 0.1,
        "max": 19.7,
        "value": 0.3,
        "step": 0.01,
        "format": "%.2f"
    },
    {
        "name": "Alkaline_Phosphotase",
        "label": "Alkaline Phosphatase (IU/L)",
        "type": "number",
        "min": 63,
        "max": 2110,
        "value": 208,
        "step": 1
    },
    {
        "name": "Alamine_Aminotransferase",
        "label": "Alanine Aminotransferase / ALT (IU/L)",
        "type": "number",
        "min": 10,
        "max": 2000,
        "value": 35,
        "step": 1
    },
    {
        "name": "Aspartate_Aminotransferase",
        "label": "Aspartate Aminotransferase / AST (IU/L)",
        "type": "number",
        "min": 10,
        "max": 4929,
        "value": 42,
        "step": 1
    },
    {
        "name": "Total_Proteins",
        "label": "Total Proteins (g/dL)",
        "type": "number",
        "min": 2.7,
        "max": 9.6,
        "value": 6.6,
        "step": 0.1,
        "format": "%.1f"
    },
    {
        "name": "Albumin",
        "label": "Albumin (g/dL)",
        "type": "number",
        "min": 0.9,
        "max": 5.5,
        "value": 3.1,
        "step": 0.1,
        "format": "%.1f"
    },
    {
        "name": "Albumin_and_Globulin_Ratio",
        "label": "Albumin / Globulin Ratio",
        "type": "number",
        "min": 0.3,
        "max": 2.8,
        "value": 0.93,
        "step": 0.01,
        "format": "%.2f"
    }
]

st.markdown(
    """
<style>
    :root {
        --primary-color: #e17055;
        --secondary-color: #fab1a0;
    }
    .main .block-container { padding-top: 1rem; }
    .main-header {
        font-size: 2.4rem;
        font-weight: 700;
        background: linear-gradient(135deg, #e17055 0%, #fab1a0 100%);
        color: white;
        text-align: center;
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.1);
    }
    .sub-header {
        font-size: 1.6rem;
        color: var(--primary-color);
        border-bottom: 2px solid var(--secondary-color);
        padding-bottom: 0.4rem;
        margin: 1rem 0;
    }
    .explanation-box {
        background: linear-gradient(135deg, #f5f7fa 0%, #e4e8f0 100%);
        padding: 1.2rem;
        border-radius: 10px;
        margin-bottom: 1.2rem;
        border-left: 5px solid var(--primary-color);
        color: #2d3436;
    }
    .prediction-result {
        font-size: 1.5rem;
        font-weight: bold;
        padding: 1.2rem;
        border-radius: 10px;
        margin-top: 1rem;
        text-align: center;
        color: #2d3436;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .bad-result { background: linear-gradient(135deg, #ff9a9e 0%, #fad0c4 100%); }
    .good-result { background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%); }
    .value-result { background: linear-gradient(135deg, #a1c4fd 0%, #c2e9fb 100%); }
    .stButton button {
        background: linear-gradient(135deg, #e17055 0%, #fab1a0 100%);
        color: white;
        font-weight: bold;
        border: none;
        padding: 0.6rem 2rem;
        border-radius: 2rem;
        transition: all 0.3s ease;
    }
    .stButton button:hover { transform: translateY(-2px); color: white; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_metrics():
    with open(METRICS_PATH) as f:
        return json.load(f)


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


def render_input(feature):
    if feature["type"] == "number":
        return st.number_input(
            feature["label"],
            min_value=feature["min"],
            max_value=feature["max"],
            value=feature["value"],
            step=feature["step"],
            format=feature.get("format"),
            key=feature["name"],
        )
    options = feature["options"]
    if isinstance(options, dict):
        choice = st.selectbox(feature["label"], list(options), key=feature["name"])
        return options[choice]
    return st.selectbox(feature["label"], options, index=feature.get("index", 0), key=feature["name"])


def render_form():
    values = {}
    groups = list(dict.fromkeys(f.get("group") for f in FEATURES))
    containers = st.tabs(groups) if groups != [None] else [st.container()]
    for group, container in zip(groups, containers):
        with container:
            cols = st.columns(3)
            group_features = [f for f in FEATURES if f.get("group") == group]
            for i, feature in enumerate(group_features):
                with cols[i % 3]:
                    values[feature["name"]] = render_input(feature)
    return pd.DataFrame([values])[[f["name"] for f in FEATURES]]


def show_prediction(model, input_df):
    probability = float(model.predict_proba(input_df)[0][1])
    positive = probability >= 0.5
    css = "good-result" if positive == POSITIVE_IS_GOOD else "bad-result"
    message = POSITIVE_TEXT if positive else NEGATIVE_TEXT
    st.markdown(f'<div class="prediction-result {css}">{message}</div>', unsafe_allow_html=True)
    st.write("")
    st.metric(PROBA_LABEL, f"{probability:.1%}")
    st.progress(probability)


def prediction_page():
    st.markdown('<div class="main-header">🩸 Liver Disease Prediction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="explanation-box">Predict liver disease from routine liver function blood test results. Fill in the details below and click '
        "<b>Predict</b>.</div>",
        unsafe_allow_html=True,
    )
    model = load_model()
    input_df = render_form()
    if st.button("Predict"):
        show_prediction(model, input_df)
        with st.expander("Input summary"):
            st.dataframe(input_df.T.rename(columns={0: "value"}), use_container_width=True)


def insights_page():
    st.markdown('<div class="main-header">📊 Data & Model Insights</div>', unsafe_allow_html=True)
    df = load_dataset()
    info = load_metrics()

    st.markdown('<div class="sub-header">Model Performance</div>', unsafe_allow_html=True)
    cols = st.columns(len(info["metrics"]))
    for col, (name, value) in zip(cols, info["metrics"].items()):
        col.metric(name, f"{value:,.4f}" if abs(value) < 10 else f"{value:,.0f}")
    st.caption(f"Evaluated on a held-out test set of {info['test_size']} rows ({info['train_size']} used for training).")

    left, right = st.columns(2)
    with left:
        st.markdown('<div class="sub-header">Feature Importance</div>', unsafe_allow_html=True)
        importance = pd.Series(info["feature_importance"]).sort_values().tail(15)
        fig, ax = plt.subplots(figsize=(6, max(3, 0.35 * len(importance))))
        importance.plot.barh(ax=ax, color="#e17055")
        ax.set_xlabel("Permutation importance")
        st.pyplot(fig)
    with right:
        st.markdown('<div class="sub-header">Target Distribution</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        if TASK == "classification":
            sns.countplot(x=df[TARGET].astype(str), ax=ax, color="#fab1a0")
        else:
            sns.histplot(df[TARGET], bins=40, kde=True, ax=ax, color="#fab1a0")
        ax.set_xlabel(TARGET)
        st.pyplot(fig)

    st.markdown('<div class="sub-header">Correlation Heatmap</div>', unsafe_allow_html=True)
    numeric = df.select_dtypes("number")
    fig, ax = plt.subplots(figsize=(min(16, 1 + 0.6 * numeric.shape[1]), min(12, 1 + 0.45 * numeric.shape[1])))
    sns.heatmap(numeric.corr(), cmap="coolwarm", center=0, annot=numeric.shape[1] <= 12, fmt=".2f", ax=ax)
    st.pyplot(fig)

    st.markdown('<div class="sub-header">Dataset Preview</div>', unsafe_allow_html=True)
    st.write(f"{df.shape[0]:,} rows × {df.shape[1]} columns")
    st.dataframe(df.head(100), use_container_width=True)
    with st.expander("Summary statistics"):
        st.dataframe(df.describe(include="all").T, use_container_width=True)


def about_page():
    st.markdown('<div class="main-header">ℹ️ About</div>', unsafe_allow_html=True)
    st.markdown(
        """
### 🩸 Liver Disease Prediction

Predict liver disease from routine liver function blood test results.

**Dataset:** [Indian Liver Patient Dataset (ILPD), UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset) — 583 records.

**Model:** Random Forest Classifier inside a scikit-learn `Pipeline` (median/most-frequent imputation, scaling and one-hot encoding).

**Pages:**
- **Prediction** — enter values and get an instant prediction
- **Insights** — model metrics, feature importance, charts and the dataset

⚠️ *This app is for educational purposes only and is not medical advice.*
"""
    )


with st.sidebar:
    selected = option_menu(
        "Liver Disease Prediction",
        ["Prediction", "Insights", "About"],
        icons=["droplet", "bar-chart-line", "info-circle"],
        menu_icon="cpu",
        default_index=0,
    )

if selected == "Prediction":
    prediction_page()
elif selected == "Insights":
    insights_page()
else:
    about_page()
