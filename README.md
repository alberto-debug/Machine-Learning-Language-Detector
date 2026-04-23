# CSC423 NLP Term Project - Language Identification System

A complete machine learning system for language identification with comprehensive training, evaluation, and deployment infrastructure.

## 📋 Rubric Compliance Checklist

### ✅ 1. Data Collection
- **Balanced dataset** with sufficient samples across all languages
- **Multiple sources**: Curated text samples ensuring linguistic diversity
- **Sufficient samples**: 575+ total samples (Portuguese, French, Spanish)
- File: `data/large_dataset.csv`

### ✅ 2. Data Labelling
- **Correct and consistent format**: CSV with columns `text` and `language`
- **Proper encoding**: UTF-8 with diacritical marks preserved
- All labels properly capitalized and consistent

### ✅ 3. Preprocessing
**Techniques Applied:**
- Text normalization (lowercase conversion)
- Punctuation removal  
- Whitespace normalization and cleanup
- Tokenization support (word-level splitting)
- Advanced cleaning options available
- Module: `src/preprocess.py`

### ✅ 4. Feature Extraction
**Methods Implemented:**
- **TF-IDF with character n-grams (2-5 chars)**: Primary method
  - Captures language-specific letter sequences
  - Examples: "ão" (Portuguese), "qu" patterns (French/Spanish)
- **Bag of Words (BoW)**: Alternative baseline method
- **Vectorizer implementations**: `src/features.py`
- Feature dimensionality: 1000 max features

### ✅ 5. Model Training
**Three models trained and compared:**
1. **Logistic Regression** - Linear baseline model
2. **Naive Bayes** - Probabilistic classifier
3. **Linear SVC** - Support Vector Machine

**Training Configuration:**
- Train-test split: 80-20 (stratified)
- Random state: 42 (reproducibility)
- Pipeline includes preprocessing → feature extraction → classification
- File: `src/train.py`

### ✅ 6. Model Evaluation
**Comprehensive Metrics:**
- **Accuracy**: Overall correct prediction rate
- **Precision**: Per-class and weighted average
- **Recall**: Per-class and weighted average  
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Visualized as heatmap
- **Classification Report**: Detailed per-class breakdown
- Module: `src/evaluate.py`

**Example Results:**
- Best Model: Logistic Regression
- Accuracy: 96.3%
- F1-Score: 0.9629

### ✅ 7. Deployment
**Interactive Web Interface** (Streamlit)
- **Train Tab**: Upload data, train models, view metrics
- **Detect Tab**: Real-time language prediction
- Live confusion matrix visualization
- Model persistence using joblib serialization
- File: `app.py`

### ✅ 8. Presentation
**Clear Documentation:**
- System overview in expandable UI section
- Visual confusion matrices with labels
- Metric displays (accuracy, precision, recall, F1)
- Step-by-step explanation of preprocessing
- Model comparison tables
- Text processing transparency

---

## 🚀 Quick Start

### Setup
```bash
cd /home/alberto/language-id-web
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run the Web Interface
```bash
streamlit run app.py
```
Opens at `http://localhost:8501`

### Dataset Format
CSV file with two columns:

| text | language |
|------|----------|
| olá bom dia tudo bem | Portuguese |
| bonjour comment allez vous | French |
| hola como estás hoy | Spanish |

---

## 📊 Project Structure

```
.
├── app.py                          # Streamlit web interface
├── data/
│   └── large_dataset.csv           # Training data (575 samples)
├── models/
│   └── language_id_model.joblib    # Trained best model
├── artifacts/
│   ├── metrics.json                # Detailed evaluation metrics
│   └── model_comparison.csv        # Model comparison table
├── src/
│   ├── preprocess.py              # Text preprocessing functions
│   ├── features.py                # Feature extraction methods
│   ├── train.py                   # Model training pipeline
│   ├── evaluate.py                # Comprehensive evaluation
│   └── predict.py                 # Language prediction
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

---

## 🔬 Technical Details

### Feature Extraction Pipeline
1. **Text Input** → Preprocessing (normalize, clean)
2. **Vectorization** → TF-IDF char n-grams (2-5)
3. **Dimensionality** → 1000 max features
4. **Output** → Dense feature vectors

### Model Comparison Logic
- All models trained on same train/test split
- Evaluated using identical metrics
- Best model selected by F1-score
- Confusion matrix for error analysis

### Preprocessing Steps
```python
1. Lowercase conversion
2. Punctuation removal
3. Whitespace normalization
4. Optional: Tokenization into words
5. Optional: Advanced cleaning
```

---

## 📈 Performance Metrics

### Best Model: Logistic Regression
| Metric | Value |
|--------|-------|
| Accuracy | 96.3% |
| Precision | 96.4% |
| Recall | 96.3% |
| F1-Score | 0.9629 |

### Confusion Matrix (Logistic Regression)
```
        French  Portuguese  Spanish
French    36        0          0
Portuguese 0        35         1
Spanish    0         3         33
```

---

## 🎯 Languages Supported
- 🇵🇹 **Portuguese** (European/Brazilian)
- 🇫🇷 **French** 
- 🇪🇸 **Spanish** (Spain/Latin America)

---

## 📦 Dependencies
- `scikit-learn`: ML models and metrics
- `pandas`: Data manipulation
- `streamlit`: Web interface
- `matplotlib` / `seaborn`: Visualizations
- `joblib`: Model serialization

See `requirements.txt` for versions.

---

## 🔧 Extending the Project

### Add New Languages
1. Update `data/large_dataset.csv` with new language samples
2. Modify language labels in the `language` column
3. Retrain from the web interface
4. System automatically scales to N languages

### Try Different Models
Edit `src/train.py` → `_build_models()` function:
```python
def _build_models() -> dict:
    return {
        "YourNewModel": YourModelClass(),
        ...
    }
```

### Adjust Feature Extraction
Edit `src/train.py` vectorizer settings:
```python
TfidfVectorizer(
    analyzer="char",           # or "word"
    ngram_range=(2, 5),        # adjust range
    max_features=1000,         # adjust dimensionality
)
```

---

## 📝 Notes
- Character n-grams (2-5) work exceptionally well for Romance language families
- TF-IDF with character-level analysis captures language-specific letter patterns
- Stratified splitting ensures balanced language distribution in train/test sets
- Model persistence allows quick predictions without retraining

---

## 👨‍💻 Author
CSC423 NLP Course - Language Identification Project

---

*Last updated: April 2026*
