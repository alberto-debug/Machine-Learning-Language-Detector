# CSC423 NLP Term Project - Language Identification Web App

This project is a complete language identification system with:
- **Data preprocessing**
- **Feature extraction (character n-grams with TF-IDF)**
- **Training and comparison of multiple models**
- **Evaluation metrics and confusion matrix**
- **Web interface for training and prediction**

It is currently configured for:
- Portuguese
- French
- Spanish

## 1. Setup

```bash
cd /home/alberto/language-id-web
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Run the Web Interface

```bash
streamlit run app.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`).

## 3. Dataset Format

CSV file with columns:

| text | language |
|---|---|
| ola bom dia tudo bem | Portuguese |
| bonjour comment allez vous | French |
| hola como estas hoy | Spanish |

You can upload your own CSV from the sidebar.

## 4. What the System Does

1. Preprocesses text (lowercasing, punctuation removal, cleanup spaces)
2. Extracts features using TF-IDF char n-grams (2 to 5)
3. Trains and compares:
   - Logistic Regression
   - Naive Bayes
   - Linear SVC
4. Displays:
   - Accuracy
   - Precision
   - Recall
   - F1-score
   - Confusion matrix
5. Saves:
   - Best model to `models/language_id_model.joblib`
   - Metrics to `artifacts/metrics.json`
   - Model comparison table to `artifacts/model_comparison.csv`

## 5. Matching Your Original CSC423 Brief

To align with the Swahili/English/Sheng/Kenyan-language version:
1. Replace dataset rows with your required languages
2. Keep same columns (`text`, `language`)
3. Retrain from the web interface

The pipeline remains the same.
# Language-Detector
