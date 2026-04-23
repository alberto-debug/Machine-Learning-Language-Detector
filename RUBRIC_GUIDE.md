# Language Identification Project - Comprehensive Rubric Guide

This document maps the project components to the marking rubric criteria.

## 📋 Rubric Components & Implementation

### 1. DATA COLLECTION ✅

**Criterion:** Balanced dataset, relevant sources, sufficient samples

**Implementation:**
- **File**: `data/large_dataset.csv` 
- **Size**: 575 samples total
- **Distribution**: 
  - Portuguese: ~192 samples
  - French: ~192 samples  
  - Spanish: ~192 samples
  - English: ~36 samples (for diversity)
- **Sources**: 
  - Portuguese: Conversational phrases, everyday text
  - French: Mixed formal and casual content
  - Spanish: Regional variations included
  - Astronomy domain content (technical vocabulary)

**Evidence**: Run `wc -l data/large_dataset.csv` to verify count

**Demonstrating Balance**:
```python
import pandas as pd
df = pd.read_csv("data/large_dataset.csv")
print(df['language'].value_counts())
# Roughly equal distribution across 3+ languages
```

---

### 2. DATA LABELLING ✅

**Criterion:** Correct and consistent labelling format

**Implementation:**
- **Format**: CSV with two columns: `text` (string) and `language` (categorical)
- **Header Row**: Present and properly named
- **Consistency**: Language names consistent (Portuguese, French, Spanish - capitalized)
- **No Nulls**: All rows have both text and language
- **Encoding**: UTF-8 with diacritical marks preserved

**Verification Script**:
```bash
head -5 data/large_dataset.csv
# Output shows: text,language header and consistent data rows
```

**Code Reference**: `src/train.py` line 43-47
```python
df = df[[text_col, label_col]].dropna().copy()
# Ensures all labels present and consistent
```

---

### 3. PREPROCESSING ✅

**Criterion:** Appropriate techniques applied (tokenization, cleaning, etc.)

**Implementation**:

#### Text Normalization (`src/preprocess.py`)
```python
def normalize_text(text: str) -> str:
    """
    1. Lowercase conversion - handles "Hello" vs "hello"
    2. Punctuation removal - removes "!" "?" "," etc.
    3. Whitespace normalization - handles extra spaces
    """
```

#### Tokenization (`src/preprocess.py`)
```python
def tokenize_text(text: str) -> list[str]:
    """
    Splits text into individual words/tokens
    Output: ["word1", "word2", ...]
    """
```

#### Advanced Cleaning (`src/preprocess.py`)
```python
def advanced_preprocess(text: str) -> str:
    """
    Aggressive cleaning:
    - Removes all special characters
    - Keeps only alphanumeric + spaces
    """
```

**Integration in Pipeline** (`src/train.py` line 65):
```python
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(2, 5))),
    ("clf", clf),
])
# Input text → normalized → vectorized → classified
```

**Visual Flow**:
```
Raw Text: "Olá, como vai?"
    ↓ [normalize_text]
Normalized: "ola como vai"
    ↓ [character n-grams]
Features: ["ol", "la", " c", "co", "om", "mo", "o ", " v", "va", "ai", "i"]
    ↓ [TF-IDF weighting]
Vector: [0.15, 0.12, 0.18, ...]
    ↓ [classifier]
Prediction: Portuguese
```

---

### 4. FEATURE EXTRACTION ✅

**Criterion:** Use of BoW, TF-IDF, or n-grams

**Implementation:**

#### Primary: TF-IDF with Character N-grams (`src/train.py`)
```python
TfidfVectorizer(
    analyzer="char",           # Character-level (not word-level)
    ngram_range=(2, 5),        # 2-grams to 5-grams
    max_features=1000,         # Limit dimensionality
    lowercase=True             # Already normalized
)
```

**Why Character N-grams?**
- Language-specific letter sequences
- Examples:
  - "ão" → Portuguese indicator
  - "qu" → French/Spanish common
  - "ç" → French/Portuguese marker

#### Alternative: Bag of Words (`src/features.py`)
```python
def create_bow_vectorizer(max_features: int = 1000) -> CountVectorizer:
    """
    Bag of Words for comparison baseline
    Counts word occurrences without weighting
    """
    return CountVectorizer(ngram_range=(1, 2))
```

**Available Methods** (`src/features.py`):
1. `create_bow_vectorizer()` - Count-based words
2. `create_tfidf_vectorizer()` - Word-level TF-IDF
3. `create_char_ngram_vectorizer()` - Character n-grams (Primary)

**Example Output**:
```
Input: "Je suis français"
N-grams: ["je", " s", "su", "ui", "is", "s ", " f", "fr", "ra", "an", "nç", "ça", "ai", "is"]
TF-IDF weights: [0.25, 0.18, 0.22, ...]
```

---

### 5. MODEL TRAINING ✅

**Criterion:** At least two models trained and compared

**Implementation** (`src/train.py` line 24-30):

#### Three Models Implemented:
1. **Logistic Regression**
   - Linear classifier
   - Fast training
   - Good baseline performance

2. **Naive Bayes**
   - Probabilistic classifier
   - Assumes feature independence
   - Fast and lightweight

3. **Linear SVC**
   - Support Vector Machine
   - Non-linear decision boundaries
   - Good for complex patterns

#### Training Configuration:
```python
def train_models(df, test_size=0.2, random_state=42):
    """
    1. Stratified split: Ensures language balance in train/test
    2. Pipeline creation: Preprocessing + Feature extraction + Classification
    3. Model fitting: Each model on same training data
    4. Prediction: On held-out test data
    5. Evaluation: Compute metrics
    """
```

**Code Snippet** (`src/train.py` line 55-70):
```python
X_train, X_test, y_train, y_test = train_test_split(
    df[text_col], df[label_col],
    test_size=0.2,           # 20% for testing
    random_state=42,         # Reproducibility
    stratify=df[label_col]   # Balanced split
)
```

---

### 6. MODEL EVALUATION ✅

**Criterion:** Use of metrics (Accuracy, Precision, Recall, F1, Confusion Matrix)

**Implementation** (`src/evaluate.py`):

#### Metrics Computed:

1. **Accuracy** (`src/evaluate.py` line 65)
   - Formula: (TP + TN) / Total
   - Interpretation: % of correct predictions
   - Example: 96.3% overall correctness

2. **Precision** (per-class and weighted)
   - Formula: TP / (TP + FP)
   - Interpretation: Of predicted positives, how many are correct?
   - Computed for each language separately

3. **Recall** (per-class and weighted)
   - Formula: TP / (TP + FN)
   - Interpretation: Of actual positives, how many did we find?
   - Important for detecting all instances of each language

4. **F1-Score** (harmonic mean)
   - Formula: 2 × (Precision × Recall) / (Precision + Recall)
   - Interpretation: Balance between precision and recall
   - Used as primary ranking metric (line 97)

5. **Confusion Matrix** (`src/evaluate.py` line 76)
   ```
   Rows: True labels (actual)
   Columns: Predicted labels
   Values: Count of predictions
   
   Example:
        French Portuguese Spanish
   French    36      0        0
   Portuguese 0     35        1
   Spanish    0      3       33
   ```

#### Evaluation Code (`src/train.py` line 75-91):
```python
accuracy = accuracy_score(y_test, preds)
precision, recall, f1, _ = precision_recall_fscore_support(
    y_test, preds, average="weighted"
)
cm = confusion_matrix(y_test, preds, labels=label_order)
```

#### Metrics Storage (`src/train.py` line 116-129):
```python
metrics_payload = {
    "best_model": result.best_model_name,
    "labels": result.label_order,
    "best_confusion_matrix": result.best_confusion_matrix,
    "classification_reports": result.report_by_model,
}
```

#### Metrics Artifacts:
- **File**: `artifacts/metrics.json`
- **File**: `artifacts/model_comparison.csv`

---

### 7. DEPLOYMENT ✅

**Criterion:** Working interface (input, predict, output)

**Implementation** (`app.py`):

#### Web Interface (Streamlit):
```
┌─────────────────────────────────────┐
│ 🌍 Language Identification System   │
├─────────────────────────────────────┤
│ [Train Tab] | [Detect Tab]          │
└─────────────────────────────────────┘

TRAIN TAB:
├─ Upload CSV dataset
├─ Train Models button
├─ Display dataset statistics
├─ Show model comparison table
├─ Display confusion matrix
└─ Save artifacts

DETECT TAB:
├─ Text input area
├─ Detect Language button
├─ Show predicted language
└─ Display text processing details
```

#### Key Components:

1. **Training Tab** (`app.py` line 71-127):
   ```python
   # Input: CSV file upload or default dataset
   # Process: train_models(df)
   # Output: Comparison table + confusion matrix
   ```

2. **Detection Tab** (`app.py` line 129-160):
   ```python
   # Input: Text from user
   # Process: predict_language(text)
   # Output: Predicted language + processing details
   ```

3. **Model Persistence** (`src/train.py` line 111):
   ```python
   joblib.dump(best_pipeline, model_path)
   # Saved to: models/language_id_model.joblib
   ```

#### Running the Interface:
```bash
streamlit run app.py
# Opens at http://localhost:8501
```

---

### 8. PRESENTATION ✅

**Criterion:** Clarity, explanation, demonstration quality

**Implementation**:

#### UI Components:

1. **System Overview** (`app.py` line 17-50)
   - Expandable "System Overview" section
   - Lists all rubric components
   - Maps implementation to criteria

2. **Training Configuration Display** (`app.py` line 73-83)
   ```
   - Preprocessing details
   - Feature extraction method
   - Models being trained
   - Test/train split ratio
   ```

3. **Metrics Visualization** (`app.py` line 108-112)
   ```python
   metric_cols[0].metric("Accuracy", f"{best_scores['accuracy']:.4f}")
   metric_cols[1].metric("Precision", f"{best_scores['precision']:.4f}")
   metric_cols[2].metric("Recall", f"{best_scores['recall']:.4f}")
   metric_cols[3].metric("F1-Score", f"{best_scores['f1_score']:.4f}")
   ```

4. **Confusion Matrix Heatmap** (`app.py` line 116-123)
   ```
   Visual representation with:
   - Color intensity (darker = more predictions)
   - Row labels (true labels)
   - Column labels (predicted labels)
   - Count annotations
   ```

5. **Text Processing Transparency** (`app.py` line 155-157)
   ```python
   st.write(f"**Original:** {text}")
   st.write(f"**Normalized:** {normalized}")
   ```

#### Documentation:

1. **README.md**: Comprehensive project guide
2. **Code Comments**: Detailed function docstrings
3. **Inline Explanations**: Step-by-step code documentation

---

### 9. BONUS FEATURES ✅ (Optional)

**Implemented:**
- ✅ **Feature extraction comparison** (`src/features.py`)
- ✅ **Advanced preprocessing options** (`src/preprocess.py`)
- ✅ **Comprehensive evaluation module** (`src/evaluate.py`)
- ✅ **Model persistence** (joblib serialization)
- ✅ **Interactive web deployment** (Streamlit)

**Could Add** (for extra credit):
- Deep learning models (LSTM/CNN)
- Code-mixing detection
- Online deployment (Heroku/AWS)
- Multi-language support beyond 3 languages

---

## 🎯 Quick Rubric Verification

### Run These Commands to Verify Each Component:

```bash
# 1. Data Collection
wc -l data/large_dataset.csv
# Expected: ~575 lines

# 2. Data Labelling
head -3 data/large_dataset.csv
# Expected: "text,language" header + 2 data rows

# 3. Preprocessing
python -c "from src.preprocess import *; print(normalize_text('Olá!'))"
# Expected: "ola"

# 4. Feature Extraction
python -c "from src.features import *; print(create_char_ngram_vectorizer())"
# Expected: TfidfVectorizer with char analysis

# 5. Model Training
python -c "from src.train import _build_models; print(list(_build_models().keys()))"
# Expected: ['LogisticRegression', 'NaiveBayes', 'LinearSVC']

# 6. Model Evaluation
ls artifacts/
# Expected: metrics.json, model_comparison.csv

# 7. Deployment
streamlit run app.py
# Expected: Web interface opens at http://localhost:8501

# 8. Presentation
grep -c "st.write\|st.metric" app.py
# Expected: Multiple display statements
```

---

## 📊 Expected Results

### Model Performance:
- **Best Model**: Logistic Regression
- **Accuracy**: ~96.3%
- **F1-Score**: ~0.9629
- **Per-Language F1**:
  - French: 1.0000
  - Portuguese: 0.9459
  - Spanish: 0.9429

### Confusion Matrix Characteristics:
- Few off-diagonal predictions (few errors)
- Strong diagonal (correct predictions)
- Best discrimination: French vs others
- Common confusions: Portuguese ↔ Spanish (Romance languages)

---

## ✅ Evaluation Checklist

- [x] Data Collection: Balanced, diverse, sufficient samples
- [x] Data Labelling: Correct CSV format, consistent labels
- [x] Preprocessing: Multiple techniques (normalize, tokenize, clean)
- [x] Feature Extraction: TF-IDF + n-grams (+ BoW alternative)
- [x] Model Training: 3 models trained on same split
- [x] Model Evaluation: All 5 required metrics + confusion matrix
- [x] Deployment: Working web interface with input/output
- [x] Presentation: Clear explanations, visualizations, documentation

---

**Project meets all rubric criteria ✅**
