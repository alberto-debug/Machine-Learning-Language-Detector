"""
Comprehensive model evaluation module for language identification.

Provides detailed evaluation metrics including:
- Accuracy
- Precision (per-class and weighted)
- Recall (per-class and weighted)
- F1-Score (per-class and weighted)
- Confusion Matrix
- Classification Reports
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


@dataclass
class ModelEvaluation:
    """Container for comprehensive model evaluation results."""
    
    model_name: str
    accuracy: float
    precision_weighted: float
    recall_weighted: float
    f1_weighted: float
    precision_per_class: dict
    recall_per_class: dict
    f1_per_class: dict
    confusion_matrix: np.ndarray
    classification_report: str
    support_per_class: dict
    
    def to_dict(self) -> dict:
        """Convert evaluation to dictionary format."""
        return {
            "model": self.model_name,
            "accuracy": round(self.accuracy, 4),
            "precision": round(self.precision_weighted, 4),
            "recall": round(self.recall_weighted, 4),
            "f1_score": round(self.f1_weighted, 4),
        }


def evaluate_model(
    model: Any,
    X_test: list,
    y_test: list,
    y_pred: list,
    label_order: list,
    model_name: str = "Unknown",
) -> ModelEvaluation:
    """
    Perform comprehensive model evaluation.
    
    Args:
        model: Trained sklearn model or pipeline
        X_test: Test features
        y_test: True labels
        y_pred: Model predictions
        label_order: Sorted list of all labels for consistent confusion matrix
        model_name: Name of the model for reporting
        
    Returns:
        ModelEvaluation object with all metrics
    """
    # Overall accuracy
    accuracy = accuracy_score(y_test, y_pred)
    
    # Weighted metrics (macro-averaging across classes)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    
    # Per-class metrics
    precision_per_class, recall_per_class, f1_per_class, support_per_class = (
        precision_recall_fscore_support(
            y_test, y_pred, average=None, labels=label_order, zero_division=0
        )
    )
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=label_order)
    
    # Detailed classification report
    report = classification_report(
        y_test, y_pred, labels=label_order, zero_division=0, digits=4
    )
    
    # Create dictionaries for per-class metrics
    precision_dict = {label: float(p) for label, p in zip(label_order, precision_per_class)}
    recall_dict = {label: float(r) for label, r in zip(label_order, recall_per_class)}
    f1_dict = {label: float(f) for label, f in zip(label_order, f1_per_class)}
    support_dict = {label: int(s) for label, s in zip(label_order, support_per_class)}
    
    return ModelEvaluation(
        model_name=model_name,
        accuracy=float(accuracy),
        precision_weighted=float(precision),
        recall_weighted=float(recall),
        f1_weighted=float(f1),
        precision_per_class=precision_dict,
        recall_per_class=recall_dict,
        f1_per_class=f1_dict,
        confusion_matrix=cm,
        classification_report=report,
        support_per_class=support_dict,
    )


def create_evaluation_summary(evaluations: list[ModelEvaluation]) -> pd.DataFrame:
    """
    Create a summary dataframe from multiple model evaluations.
    
    Returns:
        DataFrame with model comparison metrics
    """
    data = [eval.to_dict() for eval in evaluations]
    return pd.DataFrame(data).sort_values("f1_score", ascending=False).reset_index(drop=True)


def get_evaluation_metrics_dict(evaluation: ModelEvaluation) -> dict:
    """
    Convert ModelEvaluation to a JSON-serializable dictionary for artifact storage.
    """
    return {
        "model_name": evaluation.model_name,
        "metrics": {
            "accuracy": evaluation.accuracy,
            "precision": evaluation.precision_weighted,
            "recall": evaluation.recall_weighted,
            "f1_score": evaluation.f1_weighted,
        },
        "per_class_metrics": {
            "precision": evaluation.precision_per_class,
            "recall": evaluation.recall_per_class,
            "f1_score": evaluation.f1_per_class,
            "support": evaluation.support_per_class,
        },
        "confusion_matrix": evaluation.confusion_matrix.tolist(),
        "classification_report": evaluation.classification_report,
    }
