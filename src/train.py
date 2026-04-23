from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.preprocess import normalize_text


@dataclass
class TrainingResult:
    best_model_name: str
    scores_df: pd.DataFrame
    report_by_model: dict
    label_order: list[str]
    best_confusion_matrix: list[list[int]]


def _build_models() -> dict:
    """
    Build classification models for language identification.
    
    Models included:
    1. Logistic Regression - linear model with good baseline performance
    2. Naive Bayes - probabilistic model assuming feature independence
    3. Linear SVC - support vector machine for classification
    """
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "NaiveBayes": MultinomialNB(),
        "LinearSVC": LinearSVC(max_iter=2000),
    }


def load_dataset(csv_path: str, text_col: str = "text", label_col: str = "language") -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    missing = {text_col, label_col} - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in dataset: {sorted(missing)}")

    df = df[[text_col, label_col]].dropna().copy()
    df[text_col] = df[text_col].astype(str).map(normalize_text)
    df[label_col] = df[label_col].astype(str).str.strip()

    if df.empty:
        raise ValueError("Dataset is empty after preprocessing.")

    label_counts = df[label_col].value_counts()
    if (label_counts < 2).any():
        bad_labels = label_counts[label_counts < 2].index.tolist()
        raise ValueError(
            f"Each language needs at least 2 samples. Too few samples for: {bad_labels}"
        )
    return df


def train_models(
    df: pd.DataFrame,
    text_col: str = "text",
    label_col: str = "language",
    test_size: float = 0.2,
    random_state: int = 42,
) -> TrainingResult:
    X_train, X_test, y_train, y_test = train_test_split(
        df[text_col],
        df[label_col],
        test_size=test_size,
        random_state=random_state,
        stratify=df[label_col],
    )

    model_defs = _build_models()
    scores = []
    reports = {}
    cms = {}
    label_order = sorted(df[label_col].unique().tolist())

    for name, clf in model_defs.items():
        pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(2, 5))),
                ("clf", clf),
            ]
        )
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, preds)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, preds, average="weighted", zero_division=0
        )

        scores.append(
            {
                "model": name,
                "accuracy": float(accuracy),
                "precision": float(precision),
                "recall": float(recall),
                "f1_score": float(f1),
                "pipeline": pipeline,
            }
        )

        reports[name] = classification_report(y_test, preds, output_dict=True, zero_division=0)
        cms[name] = confusion_matrix(y_test, preds, labels=label_order).tolist()

    scores_df = pd.DataFrame(scores).sort_values("f1_score", ascending=False).reset_index(drop=True)
    best_model_name = scores_df.iloc[0]["model"]
    best_cm = cms[best_model_name]
    return TrainingResult(
        best_model_name=best_model_name,
        scores_df=scores_df,
        report_by_model=reports,
        label_order=label_order,
        best_confusion_matrix=best_cm,
    )


def save_artifacts(
    result: TrainingResult,
    model_dir: str = "models",
    artifacts_dir: str = "artifacts",
) -> tuple[Path, Path, Path]:
    model_path = Path(model_dir) / "language_id_model.joblib"
    metrics_path = Path(artifacts_dir) / "metrics.json"
    comparison_path = Path(artifacts_dir) / "model_comparison.csv"

    Path(model_dir).mkdir(parents=True, exist_ok=True)
    Path(artifacts_dir).mkdir(parents=True, exist_ok=True)

    best_pipeline = result.scores_df.iloc[0]["pipeline"]
    joblib.dump(best_pipeline, model_path)

    comparison_export = result.scores_df.drop(columns=["pipeline"]).copy()
    comparison_export.to_csv(comparison_path, index=False)

    metrics_payload = {
        "best_model": result.best_model_name,
        "labels": result.label_order,
        "best_confusion_matrix": result.best_confusion_matrix,
        "classification_reports": result.report_by_model,
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return model_path, metrics_path, comparison_path
