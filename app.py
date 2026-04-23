from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src.predict import predict_language
from src.train import load_dataset, save_artifacts, train_models

st.set_page_config(page_title="Language Identification System", layout="wide")
st.title("Language Identification System")
st.caption("Multi-language detection using machine learning (French, Portuguese, Spanish)")


default_dataset = Path("data/sample_data.csv")

tab_train, tab_detect = st.tabs(["Train", "Detect"])

with tab_train:
    st.subheader("Model Training Pipeline")
    
    col1, col2 = st.columns([2, 1])
    with col1:
        st.write("**Training Configuration:**")
        st.markdown("""
        - **Preprocessing**: Text normalization, punctuation removal, whitespace cleanup
        - **Feature Extraction**: TF-IDF with character n-grams (2-5 characters)
        - **Models**: Logistic Regression, Naive Bayes, Linear SVC
        - **Test Split**: 20% test data (stratified)
        """)
    
    with col2:
        st.metric("Languages", "3", delta="French, Portuguese, Spanish")
    
    uploaded_file = st.file_uploader("Upload CSV dataset", type=["csv"])
    st.caption("Expected columns: `text`, `language`")

    if st.button("Train Models", type="primary"):
        with st.spinner("Training models..."):
            try:
                dataset_path = uploaded_file if uploaded_file is not None else str(default_dataset)
                df = load_dataset(dataset_path)
                
                # Display dataset info
                st.info(f"Dataset loaded: {len(df)} samples across {df['language'].nunique()} languages")
                st.write("**Language distribution:**")
                st.bar_chart(df['language'].value_counts())
                
                result = train_models(df)
                model_path, metrics_path, comparison_path = save_artifacts(result)

                comparison_df = pd.read_csv(comparison_path)
                st.success(f"Training complete! Best model: **{result.best_model_name}**")
                
                # Display metrics in tabs
                metric_cols = st.columns(4)
                best_scores = comparison_df.iloc[0]
                metric_cols[0].metric("Accuracy", f"{best_scores['accuracy']:.4f}")
                metric_cols[1].metric("Precision", f"{best_scores['precision']:.4f}")
                metric_cols[2].metric("Recall", f"{best_scores['recall']:.4f}")
                metric_cols[3].metric("F1-Score", f"{best_scores['f1_score']:.4f}")
                
                st.subheader("Model Comparison")
                st.dataframe(comparison_df, use_container_width=True)

                st.subheader("Confusion Matrix (Best Model)")
                labels = result.label_order
                cm = result.best_confusion_matrix
                fig, ax = plt.subplots(figsize=(2.2, 1.8))
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
                           xticklabels=labels, yticklabels=labels, ax=ax, cbar=False, annot_kws={"size": 8})
                ax.set_xlabel("Predicted", fontsize=8)
                ax.set_ylabel("True", fontsize=8)
                ax.set_title(f"Confusion Matrix - {result.best_model_name}", fontsize=9)
                ax.tick_params(labelsize=7)
                st.pyplot(fig, use_container_width=False)
                
                st.success(f"Models saved to `models/` | Metrics saved to `artifacts/`")
            except Exception as exc:
                st.error(f"Training failed: {exc}")

with tab_detect:
    st.subheader("Language Detection")
    text = st.text_area("Enter short text", placeholder="Type a sentence to detect language...", height=100)
    
    if st.button("Detect Language", type="secondary"):
        if text.strip():
            try:
                prediction = predict_language(text)
                
                # Display result prominently
                st.success(f"Detected Language: **{prediction}**")
                st.write(f"*(Supported: French, Portuguese, Spanish)*")
                
                # Show processed text for transparency
                with st.expander("Text Processing Details"):
                    from src.preprocess import normalize_text
                    normalized = normalize_text(text)
                    st.write(f"**Original:** {text}")
                    st.write(f"**Normalized:** {normalized}")
                    st.caption("Text: lowercase, punctuation removed, whitespace cleaned before prediction")
                    
            except FileNotFoundError:
                st.warning("Model not found. Please train a model first from the Train tab.")
        else:
            st.warning("Please enter some text to detect.")
