"""
Feature extraction techniques for language identification.

This module provides multiple feature extraction methods:
1. Bag of Words (BoW) - Count-based representation
2. TF-IDF - Weighted term frequency-inverse document frequency
3. Character n-grams - Character-level features for language-specific patterns
"""

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


def create_bow_vectorizer(max_features: int = 1000) -> CountVectorizer:
    """
    Create a Bag of Words (Count Vectorizer) for feature extraction.
    
    BoW represents text as counts of word occurrences.
    Useful for: Fast, interpretable baseline models.
    """
    return CountVectorizer(
        max_features=max_features,
        lowercase=True,
        stop_words=None,  # Keep all words for language identification
        ngram_range=(1, 2),
    )


def create_tfidf_vectorizer(max_features: int = 1000) -> TfidfVectorizer:
    """
    Create a TF-IDF (Term Frequency-Inverse Document Frequency) vectorizer.
    
    TF-IDF weights terms by their importance in the corpus.
    Better at highlighting distinguishing features between languages.
    """
    return TfidfVectorizer(
        max_features=max_features,
        lowercase=True,
        stop_words=None,
        ngram_range=(1, 2),
    )


def create_char_ngram_vectorizer(ngram_range: tuple = (2, 5)) -> TfidfVectorizer:
    """
    Create a character-level n-gram TF-IDF vectorizer.
    
    Analyzes character sequences rather than words.
    Excellent for language identification (captures language-specific letter patterns).
    
    Args:
        ngram_range: Tuple of (min_n, max_n) for character n-grams
    """
    return TfidfVectorizer(
        analyzer="char",
        ngram_range=ngram_range,
        lowercase=True,
        max_features=1000,
    )


def get_vectorizer_info() -> dict:
    """Get information about available vectorizers."""
    return {
        "bow": {
            "name": "Bag of Words",
            "description": "Count-based word frequency representation",
            "pros": "Fast, interpretable, lightweight",
            "cons": "Loses word order, sensitive to vocabulary size",
        },
        "tfidf": {
            "name": "TF-IDF (Word-level)",
            "description": "Weighted word importance representation",
            "pros": "Handles term importance, normalizes document length",
            "cons": "Still doesn't capture character-level patterns",
        },
        "char_ngram": {
            "name": "Character N-grams (TF-IDF)",
            "description": "Character sequence patterns with TF-IDF weighting",
            "pros": "Captures language-specific letter patterns, robust to spelling",
            "cons": "Higher dimensionality, computationally more expensive",
        },
    }
