from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src.predict import predict_language
from src.train import load_dataset, save_artifacts, train_models

st.set_page_config(page_title="Language Identification System", layout="wide")
st.title("Language Identification System")
st.caption("Train models and detect language for short text (Portuguese, French, Spanish).")

default_dataset = Path("data/sample_data.csv")

tab_train, tab_detect = st.tabs(["Train", "Detect"])

with tab_train:
    st.subheader("Model Training")
    st.write("Models compared: Logistic Regression, Naive Bayes, Linear SVC")
    
    uploaded_file = st.file_uploader("Upload CSV dataset", type=["csv"])
    st.caption("Expected columns: `text`, `language`")

    if st.button("Train models", type="primary"):
        try:
            dataset_path = uploaded_file if uploaded_file is not None else str(default_dataset)
            df = load_dataset(dataset_path)
            result = train_models(df)
            model_path, metrics_path, comparison_path = save_artifacts(result)

            comparison_df = pd.read_csv(comparison_path)
            st.success(f"Training complete. Best model: {result.best_model_name}")
            st.dataframe(comparison_df, use_container_width=True)

            labels = result.label_order
            cm = result.best_confusion_matrix
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ax.set_title(f"Confusion Matrix ({result.best_model_name})")
            st.pyplot(fig)
        except Exception as exc:
            st.error(f"Training failed: {exc}")

with tab_detect:
    st.subheader("Language Detection")
    text = st.text_area("Enter short text", placeholder="Type a sentence to detect language...")

    if st.button("Detect language"):
        if not text.strip():
            st.warning("Please enter text first.")
        else:
            try:
                pred = predict_language(text)
                st.success(f"Predicted language: **{pred}**")
            except Exception as exc:
                st.error(str(exc))
