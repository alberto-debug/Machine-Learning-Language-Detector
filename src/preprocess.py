import re
import string


def normalize_text(text: str) -> str:
    """
    Normalize text by:
    1. Converting to lowercase
    2. Removing punctuation
    3. Normalizing whitespace
    """
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_text(text: str) -> list[str]:
    """
    Tokenize text into words/tokens.
    Includes basic word tokenization after normalization.
    """
    normalized = normalize_text(text)
    tokens = normalized.split()
    return tokens


def advanced_preprocess(text: str) -> str:
    """
    Advanced preprocessing including:
    1. Normalization
    2. Removal of extra whitespace
    3. Handling of special characters
    """
    text = str(text).lower()
    # Keep only alphanumeric and spaces for more aggressive cleaning
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
