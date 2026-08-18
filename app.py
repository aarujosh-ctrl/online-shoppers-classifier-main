"""
Streamlit app — Online Shoppers Purchasing Intention classifiers.

Minimal version: title, model selector, file upload, and a results table.
No explanatory text, expanders, metrics cards, or charts.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Needed so joblib can unpickle ThresholdClassifier-wrapped models.
from model.threshold_classifier import ThresholdClassifier  # noqa: F401

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
DEFAULT_TEST = ROOT / "test_data.csv"

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "kNN": "knn.joblib",
    "Naive Bayes": "naive_bayes.joblib",
    "Random Forest (Ensemble)": "random_forest_ensemble.joblib",
}


@st.cache_resource
def load_artifacts():
    models = {}
    for name, filename in MODEL_FILES.items():
        path = MODEL_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing model file: {path}")
        models[name] = joblib.load(path)

    label_encoder = joblib.load(MODEL_DIR / "label_encoder.joblib")
    with open(MODEL_DIR / "metrics.json", encoding="utf-8") as f:
        meta = json.load(f)
    return models, label_encoder, meta


@st.cache_data
def load_default_test() -> pd.DataFrame:
    return pd.read_csv(DEFAULT_TEST)


def prepare_x(df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    feature_order = meta["feature_order"]
    missing = [c for c in feature_order if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")
    return df[feature_order].copy()


def main():
    st.set_page_config(
        page_title="Online Shoppers Classifier",
        page_icon="🛒",
        layout="wide",
    )

    try:
        models, label_encoder, meta = load_artifacts()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    if not DEFAULT_TEST.exists():
        st.error("Missing test_data.csv in the project folder.")
        st.stop()

    st.title("🛒 Online Shoppers Purchasing Intention")
    st.subheader("Purchase Intention Classification Models")

    model_name = st.selectbox("Select Classification Model", list(MODEL_FILES.keys()))
    uploaded = st.file_uploader("Upload test_data.csv", type=["csv"])

    if uploaded is not None:
        df = pd.read_csv(uploaded)
        st.info(f"Uploaded file loaded: {uploaded.name}")
    else:
        df = load_default_test()
        st.info("Using default test_data.csv")

    try:
        X = prepare_x(df, meta)
    except Exception as exc:
        st.error(f"Could not prepare data: {exc}")
        st.stop()

    model = models[model_name]
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]
    pred_labels = label_encoder.inverse_transform(y_pred)

    result = df.copy()
    result.insert(0, "S.No", range(1, len(result) + 1))
    result["Predicted_Revenue"] = pred_labels
    result["Purchase_Probability"] = np.round(y_proba, 4)

    st.dataframe(result, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
